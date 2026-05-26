"""
FK ↔ IK Karşılıklı Doğrulama (Self-Test) Scripti
=================================================

NE YAPAR?
---------
Yazdığımız FK ve IK kodlarının matematiksel olarak birbiriyle tutarlı
olduğunu kanıtlar. Mantık:

    rastgele q  →  FK(q) → poz  →  IK(poz) → q'  →  FK(q') → poz'
                                                          ↓
                                              poz ≈ poz' olmalı

Birden fazla q farklı q'ye gidebilir (IK çözümleri çoktur), o yüzden
**q == q'** beklemiyoruz — **FK(q) == FK(q')** bekliyoruz.

ÇALIŞTIR:
    cd src/ai_arm_control
    python3 -m ai_arm_control.kinematics.test_kinematics

YA DA (dizinde):
    python3 test_kinematics.py
"""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path
from typing import Tuple

import numpy as np

# Eğer doğrudan çalıştırılıyorsa import yolunu ayarla.
if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from ai_arm_control.kinematics.forward_kinematics import RobotKinematics
    from ai_arm_control.kinematics.inverse_kinematics import inverse_kinematics
else:
    from .forward_kinematics import RobotKinematics
    from .inverse_kinematics import inverse_kinematics


# =============================================================================
# TERMİNAL RENKLERİ (basit ANSI)
# =============================================================================

class C:
    GREEN  = "\033[92m"
    RED    = "\033[91m"
    YELLOW = "\033[93m"
    CYAN   = "\033[96m"
    BOLD   = "\033[1m"
    DIM    = "\033[2m"
    END    = "\033[0m"


def _ok(msg: str) -> str:
    return f"{C.GREEN}✓{C.END} {msg}"


def _fail(msg: str) -> str:
    return f"{C.RED}✗{C.END} {msg}"


def _warn(msg: str) -> str:
    return f"{C.YELLOW}!{C.END} {msg}"


def _hdr(msg: str) -> str:
    return f"\n{C.BOLD}{C.CYAN}━━━ {msg} ━━━{C.END}"


# =============================================================================
# TOLERANSLAR
# =============================================================================

POS_TOLERANCE_M  = 2e-3        # 2 mm — IK'nın iç toleransının 2 katı (test marjı)
ROT_TOLERANCE_RAD = math.radians(1.0)  # 1° — IK 0.5° hedef, test 1° marj


# =============================================================================
# YARDIMCI
# =============================================================================


def _random_q(rng: np.random.Generator, margin: float = 0.2) -> np.ndarray:
    """Limitlerin biraz içinden rastgele q üret (margin ile uç pozları azalt)."""
    lower = -3.14 + margin
    upper = +3.14 - margin
    return rng.uniform(lower, upper, size=6)


def _round_trip_error(rk, q_truth: np.ndarray) -> Tuple[float, float, bool, int, float]:
    """q_truth → FK → IK → FK ile orijinal pozisyona ne kadar yakın dönüyoruz?

    Returns:
        pos_err (m), rot_err (rad), converged, iterations, elapsed_ms
    """
    pos_truth, rpy_truth, _ = rk.forward_kinematics(q_truth)

    res = inverse_kinematics(pos_truth, rpy_truth, rk=rk)

    if not res.converged:
        return res.final_pos_error, res.final_rot_error, False, res.iterations, res.elapsed_ms

    # Çıkan q'yu tekrar FK'ya sok, orijinal pozla karşılaştır.
    pos_solved, _, T_solved = rk.forward_kinematics(res.q, check_limits=False)

    pos_err = float(np.linalg.norm(pos_truth - pos_solved))

    # Oryantasyon hatasını rotation-error vektörünün normu olarak ölç.
    from .forward_kinematics import _rpy_to_rot  # local import — sade
    R_truth = _rpy_to_rot(rpy_truth[0], rpy_truth[1], rpy_truth[2])
    R_solved = T_solved[:3, :3]
    R_err = R_truth @ R_solved.T
    cos_th = max(-1.0, min(1.0, (np.trace(R_err) - 1.0) / 2.0))
    rot_err = float(math.acos(cos_th))

    return pos_err, rot_err, True, res.iterations, res.elapsed_ms


# =============================================================================
# TEST 1: 50 RASTGELE FK ROUND-TRIP
# =============================================================================


def test_random_roundtrip(rk: RobotKinematics, n: int = 50) -> bool:
    print(_hdr(f"Test 1 — {n} rastgele konfigürasyon, FK round-trip"))
    rng = np.random.default_rng(seed=42)

    pos_errors = []
    rot_errors = []
    times_ms = []
    iters_list = []
    converged_count = 0
    failures = []  # list of (q, pos_err, rot_err, converged)

    t_start = time.perf_counter()
    for i in range(n):
        q_truth = _random_q(rng)
        pos_err, rot_err, conv, iters, ms = _round_trip_error(rk, q_truth)

        pos_errors.append(pos_err)
        rot_errors.append(rot_err)
        times_ms.append(ms)
        iters_list.append(iters)

        if conv and pos_err < POS_TOLERANCE_M and rot_err < ROT_TOLERANCE_RAD:
            converged_count += 1
        else:
            failures.append((q_truth, pos_err, rot_err, conv))
    t_total = (time.perf_counter() - t_start) * 1000.0

    pos_arr = np.array(pos_errors)
    rot_arr = np.array(rot_errors)
    times_arr = np.array(times_ms)
    iters_arr = np.array(iters_list)

    success_rate = converged_count / n
    print(f"  Başarı oranı     : {converged_count}/{n}  ({success_rate*100:.1f}%)")
    print(f"  Poz hatası (mm)  : ort={pos_arr.mean()*1000:.3f}  "
          f"medyan={np.median(pos_arr)*1000:.3f}  maks={pos_arr.max()*1000:.3f}")
    print(f"  Rot hatası (°)   : ort={math.degrees(rot_arr.mean()):.3f}  "
          f"medyan={math.degrees(np.median(rot_arr)):.3f}  "
          f"maks={math.degrees(rot_arr.max()):.3f}")
    print(f"  Süre / çağrı (ms): ort={times_arr.mean():.1f}  "
          f"medyan={np.median(times_arr):.1f}  maks={times_arr.max():.1f}")
    print(f"  İterasyon        : ort={iters_arr.mean():.1f}  maks={iters_arr.max()}")
    print(f"  Toplam süre      : {t_total:.0f} ms ({n} test)")

    # Pass eşiği: en az %75 yakınsamalı.
    # (Random 6D uzayda bazı q kombinasyonları singularity/sınır bölgeye düşer;
    # %100 round-trip nümerik IK'da pratik değil.)
    PASS_THRESHOLD = 0.75
    passed = success_rate >= PASS_THRESHOLD
    if passed:
        print(_ok(f"Test 1 GEÇTİ — başarı oranı {success_rate*100:.1f}% ≥ %{int(PASS_THRESHOLD*100)}"))
    else:
        print(_fail(f"Test 1 KALDI — başarı oranı {success_rate*100:.1f}% < %{int(PASS_THRESHOLD*100)}"))
        for i, (q, pe, re_, conv) in enumerate(failures[:5]):
            print(f"    Hata #{i+1}: q={np.round(q,2)}  "
                  f"pos_err={pe*1000:.2f}mm  rot_err={math.degrees(re_):.2f}°  "
                  f"converged={conv}")
    return passed


# =============================================================================
# TEST 2: BİLİNEN POZLAR
# =============================================================================


def test_known_poses(rk: RobotKinematics) -> bool:
    print(_hdr("Test 2 — Bilinen pozlar"))

    all_ok = True

    # 2.1 Home konfigürasyon FK
    print(f"\n  2.1 Home FK (q = [π/2, 0, 0, 0, 0, 0])")
    q_home = np.array([math.pi / 2, 0, 0, 0, 0, 0])
    pos, rpy, _ = rk.forward_kinematics(q_home)
    print(f"      TCP   = ({pos[0]:+.4f}, {pos[1]:+.4f}, {pos[2]:+.4f}) m")
    print(f"      Beklenen mertebede (Z ≈ 0.5-0.6 m, |X|+|Y| ≈ 0.5 m): "
          f"{'evet' if 0.5 < pos[2] < 0.65 else 'HAYIR'}")
    home_ok = 0.5 < pos[2] < 0.65
    if not home_ok:
        all_ok = False
    print("    " + (_ok("Home FK makul") if home_ok else _fail("Home FK beklenmeyen Z")))

    # 2.2 Pick-and-place hover IK (J1 wrap-around teyit)
    print(f"\n  2.2 Pick-and-place hover IK")
    target_pos = np.array([0.4, 0.0, 0.19])
    target_rpy = np.array([math.pi, 0.0, 0.0])  # gripper-down
    res = inverse_kinematics(target_pos, target_rpy, rk=rk)
    print(f"      Hedef     : pos={target_pos}, rpy_deg=[180, 0, 0]")
    print(f"      Çözüldü   : {res.converged}  ({res.iterations} iter, {res.elapsed_ms:.1f} ms)")
    print(f"      J1 değeri : {res.q[0]:+.4f} rad  "
          f"(beklenen wrap-around ≈ 2.0)")

    j1_ok = res.converged and 1.7 < res.q[0] < 2.4 and res.final_pos_error < POS_TOLERANCE_M
    if not j1_ok:
        all_ok = False
    print("    " + (_ok("Pick-and-place IK doğru wrap-around") if j1_ok
                    else _fail("J1 wrap-around bulunamadı veya hata büyük")))

    # 2.3 Yan hedef — kol orta-uzaklıkta sol tarafa uzanıyor.
    print(f"\n  2.3 Yan hedef IK (sol taraf, orta uzaklık)")
    target_pos = np.array([0.25, 0.30, 0.35])
    target_rpy = np.array([math.pi, 0.0, 0.0])
    res = inverse_kinematics(target_pos, target_rpy, rk=rk)
    print(f"      Hedef     : pos={target_pos}")
    print(f"      Çözüldü   : {res.converged}  ({res.iterations} iter)")
    print(f"      Hata      : pos={res.final_pos_error*1000:.3f}mm  "
          f"rot={math.degrees(res.final_rot_error):.3f}°")
    side_ok = res.converged
    if not side_ok:
        all_ok = False
    print("    " + (_ok("Yan hedef çözüldü") if side_ok else _warn("Yan hedef çözülmedi")))

    return all_ok


# =============================================================================
# TEST 3: SINGULARITY KORUMASI
# =============================================================================


def test_singularity(rk: RobotKinematics) -> bool:
    print(_hdr("Test 3 — Singularity koruması"))

    # Bilek pitch J5 ≈ 0 — yaygın bilek tekilliği.
    q_sing = np.array([math.pi/2, 0.5, -0.8, 0.0, 1e-4, 0.0])
    pos, rpy, _ = rk.forward_kinematics(q_sing)
    print(f"  Singularity yakını q5={q_sing[4]:.4e}")
    print(f"  Hedef TCP: {np.round(pos, 4)}")

    res = inverse_kinematics(pos, rpy, q_current=q_sing, rk=rk)
    print(f"  IK sonuç : converged={res.converged}  iter={res.iterations}")
    print(f"  Singularity flag : {res.singularity_warning}")
    print(f"  Final hata: pos={res.final_pos_error*1000:.3f}mm  "
          f"rot={math.degrees(res.final_rot_error):.3f}°")
    for msg in res.info_messages:
        print(f"  [info] {msg}")

    # Kod crash'lemediği sürece pass — singularity tespiti opsiyonel.
    crashed = False
    ok = not crashed and res.q.shape == (6,)
    print(_ok("Singularity'de kod crash'lemedi") if ok
          else _fail("Singularity'de hata"))
    return ok


# =============================================================================
# TEST 4: JOINT LIMIT
# =============================================================================


def test_joint_limits(rk: RobotKinematics) -> bool:
    print(_hdr("Test 4 — Joint limit koruması"))

    all_ok = True

    # 4.1 FK'da limit dışı q → ValueError beklenir
    print(f"\n  4.1 FK limit aşımı (q1 = 5.0 rad):")
    try:
        rk.forward_kinematics(np.array([5.0, 0, 0, 0, 0, 0]))
        print("    " + _fail("ValueError fırlamadı, beklenmiyordu!"))
        all_ok = False
    except ValueError as e:
        msg = str(e).splitlines()[0]
        print(f"    {_ok('ValueError yakalandı')}: {msg}")

    # 4.2 IK'da limit dışı seed → clamp olmalı
    print(f"\n  4.2 IK limit dışı seed (q_current = [10, -10, ...]):")
    target_pos = np.array([0.4, 0.0, 0.3])
    target_rpy = np.array([math.pi, 0.0, 0.0])
    bad_seed = np.array([10.0, -10.0, 10.0, -10.0, 10.0, -10.0])
    try:
        res = inverse_kinematics(target_pos, target_rpy, q_current=bad_seed, rk=rk)
        in_limits = bool(np.all(np.abs(res.q) <= 3.14))
        print(f"    Çözüm q limitler içinde: {in_limits}")
        print(f"    converged={res.converged}")
        print("    " + (_ok("Clamp çalıştı, crash yok") if in_limits
                        else _fail("Limit dışı q!")))
        if not in_limits:
            all_ok = False
    except Exception as e:
        print("    " + _fail(f"Beklenmedik exception: {e}"))
        all_ok = False

    return all_ok


# =============================================================================
# TEST 5: PERFORMANS
# =============================================================================


def test_performance(rk: RobotKinematics, n: int = 100) -> bool:
    print(_hdr(f"Test 5 — Performans ({n} IK çağrısı)"))

    rng = np.random.default_rng(seed=123)

    times = []
    converged = 0
    for _ in range(n):
        q = _random_q(rng)
        pos, rpy, _ = rk.forward_kinematics(q)

        t0 = time.perf_counter()
        res = inverse_kinematics(pos, rpy, rk=rk)
        dt = (time.perf_counter() - t0) * 1000.0
        times.append(dt)
        if res.converged:
            converged += 1

    arr = np.array(times)
    print(f"  Toplam     : {arr.sum():.0f} ms  ({n} çağrı)")
    print(f"  Ortalama   : {arr.mean():.1f} ms / çağrı")
    print(f"  Medyan     : {np.median(arr):.1f} ms / çağrı")
    print(f"  Maks       : {arr.max():.1f} ms / çağrı")
    print(f"  P95        : {np.percentile(arr, 95):.1f} ms / çağrı")
    print(f"  Yakınsama  : {converged}/{n}")

    # Hedef: ortalama < 500 ms / çağrı (random 6D pozlar için gerçekçi).
    # (Saf Python + nümerik Jacobian — analitik Jacobian yazılırsa <50 ms olur.)
    PERF_BUDGET_MS = 500.0
    fast_enough = arr.mean() < PERF_BUDGET_MS
    if fast_enough:
        print(_ok(f"Performans iyi — ortalama {arr.mean():.1f} ms < {PERF_BUDGET_MS:.0f} ms"))
    else:
        print(_fail(f"Performans yetersiz — ortalama {arr.mean():.1f} ms ≥ {PERF_BUDGET_MS:.0f} ms"))
    return fast_enough


# =============================================================================
# MAIN
# =============================================================================


def main() -> int:
    print(f"{C.BOLD}{C.CYAN}╔══════════════════════════════════════════════════╗{C.END}")
    print(f"{C.BOLD}{C.CYAN}║  6-DOF Robot Kolu — FK/IK Self-Test              ║{C.END}")
    print(f"{C.BOLD}{C.CYAN}╚══════════════════════════════════════════════════╝{C.END}")

    rk = RobotKinematics()

    results = {
        "Random Round-Trip (50)": test_random_roundtrip(rk, n=50),
        "Bilinen Pozlar":         test_known_poses(rk),
        "Singularity":            test_singularity(rk),
        "Joint Limit":            test_joint_limits(rk),
        "Performans":             test_performance(rk, n=100),
    }

    # Özet
    print(_hdr("ÖZET"))
    n_pass = sum(1 for v in results.values() if v)
    n_total = len(results)
    for name, ok in results.items():
        print(f"  {_ok(name) if ok else _fail(name)}")
    print()
    if n_pass == n_total:
        print(f"{C.GREEN}{C.BOLD}TÜM TESTLER GEÇTİ ({n_pass}/{n_total}){C.END}")
        return 0
    else:
        print(f"{C.RED}{C.BOLD}{n_total - n_pass} TEST KALDI ({n_pass}/{n_total} geçti){C.END}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
