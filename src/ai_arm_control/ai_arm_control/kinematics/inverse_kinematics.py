"""
Ters Kinematik (Inverse Kinematics) — Standalone Modül
=======================================================

NE YAPAR?
---------
Uzayda bir hedef poz (X, Y, Z + RPY) ver → kolun 6 motorunun bu hedefe
ulaşmak için hangi açılara gitmesi gerektiğini söyler.

NEDEN SAYISAL (NÜMERİK) ÇÖZÜM?
------------------------------
URDF'in joint origin'lerinde tuhaf RPY rotasyonları var (1.2093, 0.74125,
1.1495, -1.1641 vb.). Bu robot **küresel-bilek (spherical wrist)**
varsayımına uymaz — yani J4/J5/J6 eksenleri tek bir noktada kesişmez.
Bu da klasik **analitik (kapalı-form) IK** çözümünün geçerli olmadığı
anlamına gelir. Onun yerine **Damped Least Squares (DLS)** kullanıyoruz.

DLS NEDİR? (5 yaşına anlatım)
-----------------------------
"Hedefe ulaşmak için motorları yavaş yavaş, küçük adımlarla çevir" demek.
Her adımda Jacobian matrisini kullanarak "şu yöne dön, daha yakına gel"
diyoruz. Eğer kol sıkıştığı bir poza yakınsa (singularity), "ağırlık"
(damping) ekleyerek çözümün patlamasını engelliyoruz.

ALGORİTMA
---------
    while error > tolerance and iter < max_iter:
        J = Jacobian(q)                       # FK'nın türevi
        dx = target_pose - current_pose       # 6D hata vektörü
        # DLS adımı: dq = J^T (J J^T + λ²I)^{-1} dx
        dq = J.T @ inv(J @ J.T + λ² · I) @ dx
        q = clip(q + dq, lower, upper)        # joint limit clamp

ÇÖZÜM KALİTESİ İÇİN ÇOKLU SEED
------------------------------
DLS lokal bir optimizer'dır — başlangıç q₀'a göre farklı lokal
minimumlara takılabilir. Bu yüzden 14 farklı başlangıç açısı deniyoruz.
Seed listesi, mevcut projedeki pick_ik stratejisinden esinlenildi
(memory: ROS2 robot arm project — J1+2.0 wrap-around offset notu).
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np

from .forward_kinematics import (
    RobotKinematics,
    _rpy_to_rot,
    _rot_to_rpy,
)


# =============================================================================
# YAPILANDIRMA: VARSAYILAN TOLERANSLAR VE LİMİTLER
# =============================================================================

DEFAULT_POS_TOLERANCE = 1e-3       # 1 mm pozisyon hatası kabul edilir
DEFAULT_ROT_TOLERANCE = 8.7e-3     # ≈ 0.5° oryantasyon hatası kabul edilir
DEFAULT_MAX_ITERATIONS = 80        # Tek seed için maks iter (erken çıkış varsa)
DEFAULT_BASE_DAMPING = 0.02        # λ — singularity uzakta küçük tutulur
DEFAULT_SINGULARITY_THRESHOLD = 1e-3  # min singular value altında uyarı
DEFAULT_STEP_SCALE = 0.6           # adım uzunluğu çarpanı (kararlılık için < 1)
DEFAULT_STAGNATION_PATIENCE = 15   # bu kadar iter boyunca progress yoksa seed'i bırak
DEFAULT_STAGNATION_TOL = 1e-4      # hata değişimi bu eşiğin altındaysa "stagnasyon"


@dataclass
class IKResult:
    """Tek bir IK çağrısının tüm sonucu — çağıran kodun hata yönetmesi için."""
    q: np.ndarray                                  # bulunan eklem açıları (6,)
    converged: bool                                # hedefe yakınsanıldı mı?
    iterations: int                                # kaç iterasyon kullanıldı
    final_pos_error: float                         # son pozisyon hatası (m)
    final_rot_error: float                         # son oryantasyon hatası (rad)
    singularity_warning: bool                      # singularity yakınında mı?
    chosen_seed_index: int                         # hangi seed çözümü buldu
    elapsed_ms: float                              # tüm IK çağrısı süresi (ms)
    info_messages: List[str] = field(default_factory=list)  # ek mesajlar


# =============================================================================
# YARDIMCI: POZ HATASI HESAPLAMA
# =============================================================================


def _pose_error(
    current_pos: np.ndarray, current_R: np.ndarray,
    target_pos: np.ndarray, target_R: np.ndarray,
) -> np.ndarray:
    """6D pozisyon + oryantasyon hata vektörü.

    Format: [dx, dy, dz, ωx, ωy, ωz]
      - dx,dy,dz : Δpozisyon (metre)
      - ωx,ωy,ωz: Açısal hata (rotation vector, rad)

    Açısal hata hesabı:
        R_error = R_target · R_current^T
        ω = log(R_error) — Rodrigues formülünün tersi

    Bu, "current'tan target'a gitmek için hangi eksende ne kadar dönmem
    lazım?" sorusunun cevabıdır.
    """
    # Pozisyon hatası — basit fark.
    pos_error = target_pos - current_pos

    # Oryantasyon hatası — R_error = R_target @ R_current^T
    R_error = target_R @ current_R.T

    # Rotation matrisinden axis-angle çıkarma (log map).
    # cos(θ) = (trace(R) - 1) / 2
    trace = np.trace(R_error)
    cos_theta = max(-1.0, min(1.0, (trace - 1.0) / 2.0))  # numerik clamp
    theta = math.acos(cos_theta)

    if theta < 1e-6:
        # Çok küçük dönüş — neredeyse hizalı. ω ≈ 0.
        rot_error = np.zeros(3, dtype=np.float64)
    elif abs(theta - math.pi) < 1e-6:
        # θ = π civarı — özel durum (axis-angle belirsizleşir).
        # En büyük diagonal elemanı bul, oradan ekseni türet.
        diag = np.array([R_error[0, 0], R_error[1, 1], R_error[2, 2]])
        i = int(np.argmax(diag))
        axis = np.zeros(3, dtype=np.float64)
        axis[i] = math.sqrt((R_error[i, i] + 1.0) / 2.0)
        for j in range(3):
            if j != i:
                axis[j] = R_error[i, j] / (2.0 * axis[i])
        rot_error = axis * theta
    else:
        # Normal durum — Rodrigues log:  ω = θ / (2 sin θ) · [R32-R23, R13-R31, R21-R12]
        factor = theta / (2.0 * math.sin(theta))
        rot_error = factor * np.array([
            R_error[2, 1] - R_error[1, 2],
            R_error[0, 2] - R_error[2, 0],
            R_error[1, 0] - R_error[0, 1],
        ], dtype=np.float64)

    return np.concatenate([pos_error, rot_error])


# =============================================================================
# JACOBIAN (NÜMERİK)
# =============================================================================


def _numerical_jacobian(
    rk: RobotKinematics,
    q: np.ndarray,
    eps: float = 1e-6,
) -> np.ndarray:
    """6x6 Jacobian'ı sonlu farklarla hesapla.

    Jacobian, FK'nın türevidir:
        J[:, i] = ∂(pose) / ∂(q_i)

    'pose' = [x, y, z, ωx, ωy, ωz] formatında (üstte tanımlı).

    Sonlu fark formülü (orta nokta):
        J[:, i] ≈ (pose(q + eps·e_i) - pose(q - eps·e_i)) / (2·eps)

    NOT: Analitik Jacobian daha hızlı olur ama URDF'in karmaşıklığıyla
    elle türetmek zor. Nümerik versiyon her iterasyonda 12 FK çağrısı
    gerektirir ama gayet hızlı (~0.5 ms).
    """
    # Önce mevcut pozu al — referans nokta.
    pos_0, _, T_0 = rk.forward_kinematics(q, check_limits=False)
    R_0 = T_0[:3, :3]

    J = np.zeros((6, 6), dtype=np.float64)

    for i in range(6):
        q_plus = q.copy()
        q_minus = q.copy()
        q_plus[i]  += eps
        q_minus[i] -= eps

        pos_p, _, T_p = rk.forward_kinematics(q_plus,  check_limits=False)
        pos_m, _, T_m = rk.forward_kinematics(q_minus, check_limits=False)

        # Pozisyon kısmı — basit sonlu fark.
        J[:3, i] = (pos_p - pos_m) / (2.0 * eps)

        # Oryantasyon kısmı — açısal hız vektörü olarak.
        # ω = log(R_p · R_m^T) / (2·eps) ile hesaplanır.
        delta_pose = _pose_error(pos_m, T_m[:3, :3], pos_p, T_p[:3, :3])
        J[3:, i] = delta_pose[3:] / (2.0 * eps)

    return J


# =============================================================================
# SEED STRATEJİSİ
# =============================================================================


def _build_seeds(target_pos: np.ndarray, q_current: Optional[np.ndarray]) -> List[np.ndarray]:
    """Çoklu IK seed listesi üret.

    Strateji — hem pick-and-place hem genel 6D pozlar için:
      A) Mevcut q (varsa) — devamlılık
      B) Pick-and-place wrap-around (J1+2.0 offset)
      C) Direkt erişim (J1 = atan2 hedefe)
      D) Geri-bakan konfigürasyon (J1 = atan2 + π)
      E) Çeşitli J2/J3 kombinasyonları (yukarı/aşağı uzanma)
      F) Home pozisyon (fallback)
      G) Pseudo-random uzayda 3 deterministic varyasyon

    NOT: Memory'deki "J1+2.0 wrap-around" notu pick-and-place için.
    Random pozlarda farklı J1 offsetleri daha verimli yakalar.
    """
    seeds: List[np.ndarray] = []

    j1_base = math.atan2(target_pos[1], target_pos[0])

    # A) Mevcut konfigürasyon varsa onu ilk seed yap.
    if q_current is not None:
        seeds.append(q_current.copy())

    # B) Pick-and-place wrap-around (J1 + 2.0).
    for j2_val in (0.30, 0.60, 1.00):
        seeds.append(np.array([j1_base + 2.0, j2_val, -1.0, 0.0, 1.2, 0.0]))

    # C) Direkt erişim — hedefe doğru bak, kolu farklı şekillerde aç.
    for j2_val, j3_val in ((0.40, -0.50), (0.80, -1.20), (-0.30, 0.60), (1.20, -2.00)):
        seeds.append(np.array([j1_base, j2_val, j3_val, 0.0, 0.5, 0.0]))

    # D) Geri-bakan (J1 + π) — kolun arkadan uzanması gerekebilen pozlar.
    seeds.append(np.array([j1_base + math.pi, 0.5, -1.0, 0.0, 0.8, 0.0]))
    seeds.append(np.array([j1_base + math.pi, -0.5, 1.0, 0.0, -0.8, 0.0]))

    # E) "Aşağıya çökmüş" konfigürasyon — düşük z hedefler için.
    seeds.append(np.array([j1_base, 1.50, -2.50, 0.0, 1.0, 0.0]))

    # F) Home — fallback.
    seeds.append(np.array([math.pi / 2, 0.0, 0.0, 0.0, 0.0, 0.0]))

    # G) Deterministic pseudo-random (her test çağrısında aynı, ama uzayı kaplar).
    seeds.append(np.array([j1_base + 1.0,  -0.7,  1.5,  1.5, -0.5,  1.0]))
    seeds.append(np.array([j1_base - 1.0,   0.3, -2.0, -1.5,  1.5, -1.0]))
    seeds.append(np.array([j1_base + 0.5,   1.2, -0.5,  2.0,  0.0,  0.5]))

    # Hepsini limitlere clamp et.
    lower = np.array([-3.14] * 6)
    upper = np.array([+3.14] * 6)
    seeds = [np.clip(s, lower, upper) for s in seeds]
    return seeds


# =============================================================================
# DAMPED LEAST SQUARES — TEK SEED İLE
# =============================================================================


def _dls_single_attempt(
    rk: RobotKinematics,
    target_pos: np.ndarray,
    target_R: np.ndarray,
    q_seed: np.ndarray,
    pos_tolerance: float,
    rot_tolerance: float,
    max_iterations: int,
    base_damping: float,
    singularity_threshold: float,
    step_scale: float,
    stagnation_patience: int = DEFAULT_STAGNATION_PATIENCE,
    stagnation_tol: float = DEFAULT_STAGNATION_TOL,
) -> Tuple[np.ndarray, int, float, float, bool]:
    """Tek bir seed'den DLS iterasyonu başlat.

    Erken çıkış: 'stagnation_patience' iterasyon boyunca toplam hata
    'stagnation_tol' kadar bile düşmüyorsa, bu seed'i bırakıp dışarı çık.

    Returns:
        q_best, iterations_used, final_pos_err, final_rot_err, singularity_seen
    """
    q = q_seed.copy()
    # Seed'i de limitlere clamp et.
    q = np.clip(q, rk.joint_limits_lower, rk.joint_limits_upper)

    singularity_seen = False

    # Hata izleme — en iyi q'yu hatırla, monotonik yakınsama varsayma.
    q_best = q.copy()
    err_best = math.inf

    pos_err_final = math.inf
    rot_err_final = math.inf

    stagnation_counter = 0

    for iteration in range(max_iterations):
        # Mevcut FK pozunu hesapla.
        cur_pos, _, T_cur = rk.forward_kinematics(q, check_limits=False)
        cur_R = T_cur[:3, :3]

        # Hata vektörü ve normları.
        err = _pose_error(cur_pos, cur_R, target_pos, target_R)
        pos_err = float(np.linalg.norm(err[:3]))
        rot_err = float(np.linalg.norm(err[3:]))
        pos_err_final, rot_err_final = pos_err, rot_err

        # En iyi q'yu güncelle (toplam ağırlıklı norm).
        total = pos_err + 0.1 * rot_err  # pozisyona ağırlık verir
        if total < err_best - stagnation_tol:
            err_best = total
            q_best = q.copy()
            stagnation_counter = 0
        else:
            stagnation_counter += 1

        # Yakınsadık mı?
        if pos_err < pos_tolerance and rot_err < rot_tolerance:
            return q.copy(), iteration + 1, pos_err, rot_err, singularity_seen

        # Erken çıkış — bu seed ilerlemiyor, bırak.
        if stagnation_counter >= stagnation_patience:
            break

        # Jacobian'ı hesapla — analitik (kapalı-form), nümerik'ten ~10x hızlı.
        J = rk.analytic_jacobian(q)

        # Singularity tespiti — SVD ile en küçük singular değere bak.
        try:
            sv = np.linalg.svd(J, compute_uv=False)
            min_sv = float(sv[-1])
        except np.linalg.LinAlgError:
            min_sv = 0.0

        # Singularity yakınsa damping'i adaptif olarak artır.
        if min_sv < singularity_threshold:
            singularity_seen = True
            # Damping'i singularity'e ters orantılı yükselt.
            damping_sq = (base_damping + (singularity_threshold - min_sv)) ** 2
        else:
            damping_sq = base_damping ** 2

        # DLS adımı: dq = J^T (J J^T + λ² I)^{-1} err
        try:
            JJt = J @ J.T
            inv_term = np.linalg.inv(JJt + damping_sq * np.eye(6))
            dq = J.T @ inv_term @ err
        except np.linalg.LinAlgError:
            # Matris singüler — adımı atla.
            break

        # Adım uzunluğunu küçült (kararlılık için).
        dq = step_scale * dq

        # Aşırı büyük adımları sınırla (numerik istikrar için).
        max_step = 0.3  # rad
        norm_dq = float(np.linalg.norm(dq))
        if norm_dq > max_step:
            dq = dq * (max_step / norm_dq)

        # Adımı uygula + joint limit clamp.
        q = q + dq
        q = np.clip(q, rk.joint_limits_lower, rk.joint_limits_upper)

    # max_iterations'a ulaşıldı — en iyi q'yu döndür.
    return q_best, max_iterations, pos_err_final, rot_err_final, singularity_seen


# =============================================================================
# ANA API: inverse_kinematics
# =============================================================================


def inverse_kinematics(
    target_position: np.ndarray,
    target_rpy: np.ndarray,
    q_current: Optional[np.ndarray] = None,
    rk: Optional[RobotKinematics] = None,
    pos_tolerance: float = DEFAULT_POS_TOLERANCE,
    rot_tolerance: float = DEFAULT_ROT_TOLERANCE,
    max_iterations: int = DEFAULT_MAX_ITERATIONS,
    base_damping: float = DEFAULT_BASE_DAMPING,
    singularity_threshold: float = DEFAULT_SINGULARITY_THRESHOLD,
    step_scale: float = DEFAULT_STEP_SCALE,
) -> IKResult:
    """Hedef poz için ters kinematik çöz.

    Parametreler
    ------------
    target_position : array (3,)
        Dünya koordinatlarında hedef XYZ (metre).
    target_rpy : array (3,)
        Dünya koordinatlarında hedef Roll-Pitch-Yaw (radyan, URDF konvansiyonu).
    q_current : array (6,), opsiyonel
        Mevcut eklem açıları. Verilirse ilk seed olarak kullanılır
        (çözümün mevcut konfigürasyona yakın çıkması için).
    rk : RobotKinematics, opsiyonel
        FK objesi. Verilmezse yeni bir tane yaratılır (her çağrıda yapılırsa
        yavaşlar — pipeline'da bir kez yaratıp tekrar kullan).
    pos_tolerance / rot_tolerance : float
        Pozisyon (m) ve oryantasyon (rad) yakınsama eşikleri.
    max_iterations : int
        Bir seed için maks iterasyon sayısı.
    base_damping : float
        DLS λ değerinin sıfır-singularity baz değeri.
    singularity_threshold : float
        Bu min-singular-value altında damping otomatik artırılır.
    step_scale : float
        DLS adımının çarpanı (1.0 = full Newton; 0.6 = daha kararlı).

    Döndürür
    --------
    IKResult
        Çözüm açıları + diagnostic bilgiler (bkz. IKResult dataclass).
    """
    t_start = time.perf_counter()
    info_messages: List[str] = []

    # Girdileri normalize et.
    target_position = np.asarray(target_position, dtype=np.float64).flatten()
    target_rpy = np.asarray(target_rpy, dtype=np.float64).flatten()
    if target_position.shape != (3,):
        raise ValueError(f"target_position 3 elemanlı olmalı, {target_position.shape} verildi.")
    if target_rpy.shape != (3,):
        raise ValueError(f"target_rpy 3 elemanlı olmalı, {target_rpy.shape} verildi.")

    # FK objesi.
    if rk is None:
        rk = RobotKinematics()

    # Hedef oryantasyon matrisi.
    target_R = _rpy_to_rot(target_rpy[0], target_rpy[1], target_rpy[2])

    # Seed listesi.
    seeds = _build_seeds(target_position, q_current)

    # Her seed'i sırayla dene; ilk yakınsayan kazanır.
    # Hiçbiri yakınsamazsa en düşük hatalı seed sonucunu döndür.
    best_overall = None  # (total_err, IKResult-like-tuple)
    converged_singularity = False

    for seed_idx, q_seed in enumerate(seeds):
        q_sol, iters, pos_err, rot_err, sing = _dls_single_attempt(
            rk=rk,
            target_pos=target_position,
            target_R=target_R,
            q_seed=q_seed,
            pos_tolerance=pos_tolerance,
            rot_tolerance=rot_tolerance,
            max_iterations=max_iterations,
            base_damping=base_damping,
            singularity_threshold=singularity_threshold,
            step_scale=step_scale,
        )

        total_err = pos_err + 0.1 * rot_err
        converged = pos_err < pos_tolerance and rot_err < rot_tolerance

        # En iyi sonucu takip et.
        if best_overall is None or total_err < best_overall[0]:
            best_overall = (total_err, q_sol, iters, pos_err, rot_err, sing, seed_idx)

        if converged:
            elapsed_ms = (time.perf_counter() - t_start) * 1000.0
            if sing:
                info_messages.append(
                    f"Singularity yakınında yakınsadı — sonuç güvenilir ama "
                    f"çevresinde ek hareket sınırlı olabilir."
                )
            return IKResult(
                q=q_sol,
                converged=True,
                iterations=iters,
                final_pos_error=pos_err,
                final_rot_error=rot_err,
                singularity_warning=sing,
                chosen_seed_index=seed_idx,
                elapsed_ms=elapsed_ms,
                info_messages=info_messages,
            )

    # Hiçbir seed yakınsamadı — en iyi sonucu döndür + uyarı.
    assert best_overall is not None
    _, q_best, iters_best, pos_e, rot_e, sing_b, idx_b = best_overall
    elapsed_ms = (time.perf_counter() - t_start) * 1000.0

    info_messages.append(
        f"Hiçbir seed yakınsamadı ({len(seeds)} seed denendi). "
        f"En iyi hata: pos={pos_e*1000:.2f}mm, rot={math.degrees(rot_e):.2f}°"
    )
    if sing_b:
        info_messages.append("En iyi sonuç singularity bölgesinde — sonuca güvenmeyin.")

    return IKResult(
        q=q_best,
        converged=False,
        iterations=iters_best,
        final_pos_error=pos_e,
        final_rot_error=rot_e,
        singularity_warning=sing_b,
        chosen_seed_index=idx_b,
        elapsed_ms=elapsed_ms,
        info_messages=info_messages,
    )


# =============================================================================
# DEMO
# =============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("6-DOF Robot Kolu — IK Demo")
    print("=" * 60)

    rk = RobotKinematics()

    # ---- TEST 1: FK round-trip ----
    # Rastgele bir q üret → FK ile pozu bul → IK'ya ver → tekrar FK ile teyit et.
    print("\n[Test 1] FK Round-trip — rastgele q → FK → IK → FK")
    q_truth = np.array([1.5708, 0.5, -0.8, 0.2, 0.7, 0.1])
    pos_truth, rpy_truth, _ = rk.forward_kinematics(q_truth)
    print(f"  Gerçek q   : {np.round(q_truth, 3)}")
    print(f"  Hedef pos  : {np.round(pos_truth, 4)}")
    print(f"  Hedef rpy  : {np.round(rpy_truth, 4)}")

    result = inverse_kinematics(pos_truth, rpy_truth, rk=rk)
    pos_solved, rpy_solved, _ = rk.forward_kinematics(result.q)

    print(f"\n  IK çözüm q : {np.round(result.q, 3)}")
    print(f"  Çözülen pos: {np.round(pos_solved, 4)}")
    print(f"  Çözülen rpy: {np.round(rpy_solved, 4)}")
    print(f"  Yakınsadı  : {result.converged}  ({result.iterations} iter)")
    print(f"  Hata       : pos={result.final_pos_error*1000:.3f}mm  "
          f"rot={math.degrees(result.final_rot_error):.3f}°")
    print(f"  Süre       : {result.elapsed_ms:.1f} ms  (seed #{result.chosen_seed_index})")

    # ---- TEST 2: Pick-and-place hover pozu ----
    print("\n[Test 2] Pick-and-place hover (yere bakan gripper)")
    target_pos = np.array([0.4, 0.0, 0.19])
    target_rpy = np.array([math.pi, 0.0, 0.0])  # gripper-down
    result = inverse_kinematics(target_pos, target_rpy, rk=rk)
    print(f"  Hedef       : pos={target_pos}, rpy_deg={np.round(np.degrees(target_rpy), 1)}")
    print(f"  Çözüm q     : {np.round(result.q, 3)}")
    print(f"  Yakınsadı   : {result.converged}  ({result.iterations} iter)")
    print(f"  Hata        : pos={result.final_pos_error*1000:.3f}mm  "
          f"rot={math.degrees(result.final_rot_error):.3f}°")
    print(f"  J1 değeri   : {result.q[0]:.4f} rad  "
          f"(beklenen wrap-around ≈ {math.atan2(target_pos[1], target_pos[0]) + 2.0:.4f})")
    print(f"  Süre        : {result.elapsed_ms:.1f} ms")
    if result.info_messages:
        for msg in result.info_messages:
            print(f"  [info] {msg}")

    # ---- TEST 3: Sınır dışı seed (clamp testi) ----
    print("\n[Test 3] Sınır dışı q_current verildiğinde — clamp olmalı, crash olmamalı")
    bad_seed = np.array([10.0, -10.0, 10.0, 0.0, 0.0, 0.0])
    try:
        result = inverse_kinematics(target_pos, target_rpy, q_current=bad_seed, rk=rk)
        print(f"  OK — crash yok. converged={result.converged}, "
              f"final q in limits: {np.all(np.abs(result.q) <= 3.14)}")
    except Exception as e:
        print(f"  HATA — beklenmedik exception: {e}")

    print("\nIK modülü düzgün yüklendi.")
