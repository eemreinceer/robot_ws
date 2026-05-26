"""
İleri Kinematik (Forward Kinematics) — Standalone Modül
========================================================

NE YAPAR?
---------
6 eksenli kola "her eklem şu kadar dönmüş" dediğinde, ucundaki TCP
(tool center point / parmak temas noktası) noktasının uzayda NEREDE
olduğunu söyler. Çıktı: (X, Y, Z) pozisyon + (Roll, Pitch, Yaw) açıları.

NEDEN BU MODÜL?
---------------
Mevcut projedeki ../forward_kinematics.py modülü ROS'a (geometry_msgs)
bağımlı. Bu modül ROS bağımsızdır — sadece numpy kullanır. Test, eğitim
ve doğrulama amaçlıdır. Pipeline'a entegrasyon ayrı bir konudur.

YAKLAŞIM
--------
DH (Denavit-Hartenberg) parametrelerini KULLANMIYORUZ. Sebebi: URDF'de
joint origin'lerinde tuhaf RPY rotasyonları var (1.2093, 0.74125, ...)
ve bunlar klasik DH formuna oturmuyor. Onun yerine her eklem için
URDF'in TAM tanımını kullanıyoruz:

    T_i = T_fixed_i  @  T_joint_i(θ_i)

  T_fixed_i  : URDF origin (sabit translation + rpy rotation)
  T_joint_i  : Eklem ekseni etrafında θ kadar dönüş (Rodrigues formülü)

Zincir:  T_world_tcp = T_1·T_2·T_3·T_4·T_5·T_6·T_tcp

ÇIKTI HASSASİYETİ
-----------------
URDF değerleri 5-6 ondalık basamak hassasiyetinde. Float64 yuvarlama
hatası dışında, bu modülün çıktısı MoveIt KDL FK ile mikrometre
seviyesinde uyumlu olmalıdır.
"""
from __future__ import annotations

import math
from typing import List, Tuple

import numpy as np


# =============================================================================
# URDF'DEN ÇIKARILMIŞ EKLEM PARAMETRELERİ
# =============================================================================
# Kaynak: src/my_robot_description/urdf/my_robot.urdf.xacro
# Bu sabit veri — robot fiziksel olarak değişmedikçe değişmez.
#
# Sıra: Joint_1 → Joint_2 → ... → Joint_6
# Her eklem için 3 alan:
#   xyz  : Parent link'e göre öteleme (metre)
#   rpy  : Parent link'e göre sabit RPY rotasyonu (radyan, Roll-Pitch-Yaw)
#   axis : Eklem dönüş ekseni (yerel koordinat sisteminde birim vektör)
# =============================================================================

# π/2 sabiti — URDF'de sıkça karşılaştığımız 90° değeri (radyan).
_PI_2 = math.pi / 2.0

# Sabit TCP ofseti: Link_6'nın yerel +Z eksenine 132 mm ileride.
# URDF'deki <joint name="Link_6_to_tcp"> fixed joint'inden alındı.
_TCP_XYZ = np.array([0.0, 0.0, 0.132], dtype=np.float64)
_TCP_RPY = np.array([0.0, 0.0, 0.0],    dtype=np.float64)

# 6 eklemin URDF parametreleri (verbatim, URDF'ten kopya).
_JOINT_PARAMS: List[dict] = [
    # ----- Joint_1: base_link → Link_1 (BEL DÖNÜŞÜ) -----
    {
        "name": "Joint_1",
        "xyz":  np.array([0.0,       0.0,       0.084],     dtype=np.float64),
        "rpy":  np.array([0.0,       0.0,       0.0],       dtype=np.float64),
        "axis": np.array([0.0,       0.0,       1.0],       dtype=np.float64),  # +Z (yerel)
    },
    # ----- Joint_2: Link_1 → Link_2 (OMUZ PITCH) -----
    {
        "name": "Joint_2",
        "xyz":  np.array([0.11106,   0.11837,   0.16],      dtype=np.float64),
        "rpy":  np.array([-_PI_2,    0.0,       1.2093],    dtype=np.float64),
        "axis": np.array([0.0,       0.0,      -1.0],       dtype=np.float64),  # -Z (yerel)
    },
    # ----- Joint_3: Link_2 → Link_3 (DİRSEK PITCH) -----
    {
        "name": "Joint_3",
        "xyz":  np.array([-0.019287, -0.29938,  0.0020019], dtype=np.float64),
        "rpy":  np.array([0.0,       0.0,       0.0],       dtype=np.float64),
        "axis": np.array([0.0,       0.0,      -1.0],       dtype=np.float64),
    },
    # ----- Joint_4: Link_3 → Link_4 (BİLEK ROLL) -----
    {
        "name": "Joint_4",
        "xyz":  np.array([-0.22999,  0.014126,  0.088023],  dtype=np.float64),
        "rpy":  np.array([_PI_2,     1.5199,   -1.4356],    dtype=np.float64),
        "axis": np.array([0.0,       0.0,      -1.0],       dtype=np.float64),
    },
    # ----- Joint_5: Link_4 → Link_5 (BİLEK PITCH) -----
    {
        "name": "Joint_5",
        "xyz":  np.array([-0.011421, 0.0051115, 0.133],     dtype=np.float64),
        "rpy":  np.array([1.5707,    0.74125,   1.1495],    dtype=np.float64),
        "axis": np.array([0.0,       0.0,       1.0],       dtype=np.float64),  # +Z
    },
    # ----- Joint_6: Link_5 → Link_6 (BİLEK YAW) -----
    {
        "name": "Joint_6",
        "xyz":  np.array([-0.073341, 0.073736,  0.0125],    dtype=np.float64),
        "rpy":  np.array([-_PI_2,   -1.1641,    0.78271],   dtype=np.float64),
        "axis": np.array([0.0,       0.0,       1.0],       dtype=np.float64),  # +Z
    },
]

# Tüm eklemler için ortak limit: ±3.14 rad (≈ ±180°).
_JOINT_LIMITS_LOWER = np.array([-3.14] * 6, dtype=np.float64)
_JOINT_LIMITS_UPPER = np.array([+3.14] * 6, dtype=np.float64)


# =============================================================================
# DÜŞÜK SEVİYE MATRİS YARDIMCILARI (sadece numpy, hiç ROS yok)
# =============================================================================


def _rot_x(angle: float) -> np.ndarray:
    """X ekseni etrafında 'angle' radyan dönüş — 3x3 dönüş matrisi.

    Standart dönüş matrisi formülü:
        Rx(θ) = [[1, 0, 0],
                 [0, cos θ, -sin θ],
                 [0, sin θ,  cos θ]]
    """
    c, s = math.cos(angle), math.sin(angle)  # cos ve sin'i bir kez hesapla — performans
    return np.array([
        [1.0, 0.0, 0.0],
        [0.0,   c,  -s],
        [0.0,   s,   c],
    ], dtype=np.float64)


def _rot_y(angle: float) -> np.ndarray:
    """Y ekseni etrafında 'angle' radyan dönüş — 3x3 dönüş matrisi."""
    c, s = math.cos(angle), math.sin(angle)
    return np.array([
        [  c, 0.0,   s],
        [0.0, 1.0, 0.0],
        [ -s, 0.0,   c],
    ], dtype=np.float64)


def _rot_z(angle: float) -> np.ndarray:
    """Z ekseni etrafında 'angle' radyan dönüş — 3x3 dönüş matrisi."""
    c, s = math.cos(angle), math.sin(angle)
    return np.array([
        [  c,  -s, 0.0],
        [  s,   c, 0.0],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)


def _rpy_to_rot(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """Roll-Pitch-Yaw (RPY) açılarından 3x3 dönüş matrisi.

    URDF konvansiyonu: RPY = Rz(yaw) · Ry(pitch) · Rx(roll)
    (önce X etrafında roll, sonra Y etrafında pitch, en son Z etrafında yaw).

    Bu sıralama 'extrinsic XYZ' veya eşdeğer olarak 'intrinsic ZYX' olarak
    da bilinir. URDF spec'i bu sırayı kullanır.
    """
    return _rot_z(yaw) @ _rot_y(pitch) @ _rot_x(roll)


def _rot_to_rpy(R: np.ndarray) -> Tuple[float, float, float]:
    """3x3 dönüş matrisinden RPY (roll, pitch, yaw) açılarını çıkar.

    URDF konvansiyonuna uygun (Rz·Ry·Rx çözümü):
        pitch = atan2(-R[2,0], sqrt(R[0,0]^2 + R[1,0]^2))
        roll  = atan2(R[2,1], R[2,2])
        yaw   = atan2(R[1,0], R[0,0])

    Gimbal lock (pitch ≈ ±π/2) durumunda yaw belirsizleşir; bu durumda
    yaw=0 kabul edilip roll geriye kalan dönüşü taşır. Bu kısmı IK
    yönsel hata hesabında değil, sadece insan-okunur RPY çıktısı için
    kullanıyoruz, dolayısıyla gimbal lock pratikte sorun çıkarmaz.
    """
    # Pitch'i hesapla. -R[2,0] = sin(pitch).
    sy = math.sqrt(R[0, 0] ** 2 + R[1, 0] ** 2)  # cos(pitch) için yardımcı

    if sy > 1e-6:  # normal durum — gimbal lock değil
        roll  = math.atan2(R[2, 1], R[2, 2])
        pitch = math.atan2(-R[2, 0], sy)
        yaw   = math.atan2(R[1, 0], R[0, 0])
    else:  # gimbal lock — pitch ≈ ±π/2
        roll  = math.atan2(-R[1, 2], R[1, 1])
        pitch = math.atan2(-R[2, 0], sy)
        yaw   = 0.0
    return roll, pitch, yaw


def _axis_rotation(axis: np.ndarray, angle: float) -> np.ndarray:
    """Rodrigues formülü: rastgele eksen 'axis' etrafında 'angle' kadar dönüş.

    Klasik formül:
        R = I + sin(θ)·[k]× + (1 - cos(θ))·[k]×²

    [k]× = axis'in 'cross-product matrix'i (skew-symmetric):
        [k]× = [[0, -kz, ky],
                [kz, 0, -kx],
                [-ky, kx, 0]]

    NOT: Eğer axis tam olarak ±X/±Y/±Z ise basit Rx/Ry/Rz kullanılabilir,
    ama Rodrigues hepsi için doğru sonuç verir ve URDF'in herhangi bir
    eksen tanımına izin verdiği için bu modül onu varsayar.
    """
    # Ekseni normalize et — URDF'de zaten birim vektör ama güvenli olalım.
    k = axis / np.linalg.norm(axis)
    kx, ky, kz = k

    # Skew-symmetric matris [k]×
    K = np.array([
        [0.0, -kz,  ky],
        [ kz, 0.0, -kx],
        [-ky,  kx, 0.0],
    ], dtype=np.float64)

    c, s = math.cos(angle), math.sin(angle)
    I3 = np.eye(3, dtype=np.float64)

    # R = I + sin(θ)·K + (1 - cos(θ))·K²
    return I3 + s * K + (1.0 - c) * (K @ K)


def _make_transform(xyz: np.ndarray, R: np.ndarray) -> np.ndarray:
    """4x4 homojen dönüşüm matrisi oluştur: 3x3 dönüş + 3x1 öteleme.

    Homojen dönüşüm formatı:
        [ R  xyz ]
        [ 0   1  ]

    Bu format dönüşümleri matris çarpımıyla zincirlememizi sağlar —
    FK'nın özü budur.
    """
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R                # üst-sol 3x3: dönüş
    T[:3,  3] = xyz              # üst-sağ 3x1: öteleme
    return T


# =============================================================================
# ANA SINIF: RobotKinematics
# =============================================================================


class RobotKinematics:
    """6-DOF robot kolu için ileri kinematik hesaplayıcı.

    Bu sınıf URDF parametrelerini sabit olarak yükler ve FK hesaplamak
    isteyen her çağrıda hızlıca dönüşüm zincirini hesaplar.
    """

    def __init__(self) -> None:
        """Constructor — sabit dönüşümleri (joint origin'leri) önceden hesapla.

        Performans hilesi: Her FK çağrısında URDF'ten 6 RPY hesaplamak
        yerine, sabit kısımları (T_fixed_i) bir kez hesaplayıp saklıyoruz.
        """
        # Her joint için sabit "origin" dönüşümünü önceden hesapla.
        self._T_fixed: List[np.ndarray] = []
        self._axes:    List[np.ndarray] = []
        self._names:   List[str]        = []

        for jp in _JOINT_PARAMS:
            # URDF origin = translation (xyz) + rotation (rpy)
            R_fixed = _rpy_to_rot(jp["rpy"][0], jp["rpy"][1], jp["rpy"][2])
            T_fixed = _make_transform(jp["xyz"], R_fixed)
            self._T_fixed.append(T_fixed)
            self._axes.append(jp["axis"])
            self._names.append(jp["name"])

        # TCP için sabit dönüşüm — Link_6'dan TCP'ye fixed joint.
        R_tcp = _rpy_to_rot(_TCP_RPY[0], _TCP_RPY[1], _TCP_RPY[2])
        self._T_tcp = _make_transform(_TCP_XYZ, R_tcp)

        # Eklem limitleri — IK ve doğrulama için lazım.
        self.joint_limits_lower = _JOINT_LIMITS_LOWER.copy()
        self.joint_limits_upper = _JOINT_LIMITS_UPPER.copy()

    # ------------------------------------------------------------------
    # PUBLIC API
    # ------------------------------------------------------------------

    def forward_kinematics(
        self,
        q: np.ndarray,
        check_limits: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """6 eklem açısı ver → TCP pozunu döndür.

        Parametreler
        ------------
        q : array-like, shape (6,)
            Eklem açıları (radyan). Sıra: [θ_1, θ_2, θ_3, θ_4, θ_5, θ_6].
        check_limits : bool, default True
            True ise q'yu joint limitlerine karşı kontrol et. Limit dışıysa
            ValueError fırlat. False ise hiç kontrol etme (test/IK için).

        Döndürür
        --------
        position : np.ndarray, shape (3,)
            TCP'nin world frame'inde XYZ pozisyonu (metre).
        rpy : np.ndarray, shape (3,)
            TCP'nin world frame'ine göre Roll-Pitch-Yaw oryantasyonu (radyan).
        T_world_tcp : np.ndarray, shape (4, 4)
            Tam homojen dönüşüm matrisi (oryantasyon + pozisyon).

        Hatalar
        -------
        ValueError
            q'nun boyutu 6 değilse, ya da check_limits=True ve eklem
            limitleri aşılırsa.
        """
        # Girdi doğrulama — basit kontrol.
        q = np.asarray(q, dtype=np.float64)
        if q.shape != (6,):
            raise ValueError(
                f"FK 6 eklem açısı bekler, {q.shape} aldı. "
                f"Girdi q'nuzun şekli (6,) olmalı."
            )

        if check_limits:
            self._validate_limits(q)

        # Zincirleme matris çarpımı.
        # Başlangıçta T = 4x4 birim matris (world frame).
        T = np.eye(4, dtype=np.float64)

        # 6 eklemi sırayla çarp.
        for i in range(6):
            # 1) Sabit URDF origin dönüşümü (önceden hesaplandı).
            T_fixed = self._T_fixed[i]
            # 2) Eklem dönüşü: eksen etrafında θ_i kadar dön.
            R_joint = _axis_rotation(self._axes[i], q[i])
            T_joint = _make_transform(np.zeros(3, dtype=np.float64), R_joint)
            # 3) Bu joint'in toplam dönüşümü = sabit · eklem
            T = T @ T_fixed @ T_joint

        # En son TCP'ye ulaşmak için sabit Link_6 → TCP dönüşümünü uygula.
        T_world_tcp = T @ self._T_tcp

        # Çıktıyı kullanıcı dostu hale getir.
        position = T_world_tcp[:3, 3].copy()
        rpy = np.array(_rot_to_rpy(T_world_tcp[:3, :3]), dtype=np.float64)

        return position, rpy, T_world_tcp

    def get_link_transforms(self, q: np.ndarray) -> List[np.ndarray]:
        """Her ara link'in world'e göre 4x4 dönüşümünü döndür.

        Visualization (RViz markers) veya Jacobian hesabı için kullanışlıdır.
        Sıra: [T_world_Link1, T_world_Link2, ..., T_world_Link6, T_world_tcp]
        """
        q = np.asarray(q, dtype=np.float64)
        if q.shape != (6,):
            raise ValueError(f"6 açı bekleniyor, {q.shape} alındı.")

        out: List[np.ndarray] = []
        T = np.eye(4, dtype=np.float64)
        for i in range(6):
            R_joint = _axis_rotation(self._axes[i], q[i])
            T_joint = _make_transform(np.zeros(3, dtype=np.float64), R_joint)
            T = T @ self._T_fixed[i] @ T_joint
            out.append(T.copy())

        T_world_tcp = T @ self._T_tcp
        out.append(T_world_tcp)
        return out

    def analytic_jacobian(self, q: np.ndarray) -> np.ndarray:
        """6x6 geometrik Jacobian'ı kapalı-form olarak hesaplar.

        Açık-zincir robot için standart formül (joint i revolute):
            J_linear_i  = z_i × (p_tcp - p_i)
            J_angular_i = z_i

          - z_i  : i'nci joint'in dünya frame'indeki dönüş ekseni (rotation öncesi)
          - p_i  : i'nci joint origin'in dünya frame'indeki pozisyonu
          - p_tcp: TCP'nin dünya frame'indeki pozisyonu

        Nümerik (sonlu fark) Jacobian'a göre ~10x daha hızlı çünkü
        12 ekstra FK çağrısı yapmıyor.

        DİKKAT: Bu "geometrik" Jacobian — açısal kısmı angular velocity
        (ω) cinsinden. Nümerik Jacobian ile aynı formatta (üstte zaten
        log-map ile ω hesaplıyorduk), bu sayede IK kodu değişmeden çalışır.
        """
        q = np.asarray(q, dtype=np.float64)
        if q.shape != (6,):
            raise ValueError(f"6 açı bekleniyor, {q.shape} alındı.")

        # Her joint için z ekseni (dünyada) ve origin pozisyonu (dünyada).
        z_axes: List[np.ndarray] = []
        p_origins: List[np.ndarray] = []

        T = np.eye(4, dtype=np.float64)
        for i in range(6):
            # i'nci joint'in origin'i (rotation öncesi dünya konumu).
            T_at_joint = T @ self._T_fixed[i]
            p_origins.append(T_at_joint[:3, 3].copy())
            # i'nci joint'in eksenini dünyaya taşı.
            z_axes.append(T_at_joint[:3, :3] @ self._axes[i])
            # Sonra rotation uygula — sonraki joint için T güncelle.
            R_joint = _axis_rotation(self._axes[i], q[i])
            T_joint = _make_transform(np.zeros(3, dtype=np.float64), R_joint)
            T = T_at_joint @ T_joint

        # TCP'nin dünya pozisyonu (T = world→Link_6, sonra TCP offseti).
        T_tcp = T @ self._T_tcp
        p_tcp = T_tcp[:3, 3]

        # Jacobian'ı doldur.
        J = np.zeros((6, 6), dtype=np.float64)
        for i in range(6):
            J[:3, i] = np.cross(z_axes[i], p_tcp - p_origins[i])
            J[3:, i] = z_axes[i]
        return J

    # ------------------------------------------------------------------
    # PRIVATE
    # ------------------------------------------------------------------

    def _validate_limits(self, q: np.ndarray) -> None:
        """Eklem limitlerini kontrol et — aşılırsa açıklayıcı hata fırlat."""
        lower_violation = q < self.joint_limits_lower
        upper_violation = q > self.joint_limits_upper

        if np.any(lower_violation) or np.any(upper_violation):
            messages = []
            for i in range(6):
                if lower_violation[i] or upper_violation[i]:
                    messages.append(
                        f"  J{i+1} ({self._names[i]}): q={q[i]:.4f} rad "
                        f"limit dışı (izinli aralık: "
                        f"[{self.joint_limits_lower[i]:.4f}, "
                        f"{self.joint_limits_upper[i]:.4f}])"
                    )
            raise ValueError(
                "Eklem açıları limit dışında:\n" + "\n".join(messages)
            )


# =============================================================================
# DEMO / SELF-CHECK — bu dosyayı doğrudan çalıştırırsan basit bir özet basar.
# =============================================================================

if __name__ == "__main__":
    rk = RobotKinematics()

    print("=" * 60)
    print("6-DOF Robot Kolu — FK Demo")
    print("=" * 60)

    # 1) Home konfigürasyon (URDF initial_position: J1=π/2, kalanlar 0).
    q_home = np.array([math.pi / 2, 0.0, 0.0, 0.0, 0.0, 0.0])
    pos, rpy, _ = rk.forward_kinematics(q_home)
    print("\n[Home] q = [π/2, 0, 0, 0, 0, 0]")
    print(f"  TCP pozisyon (m)  : x={pos[0]:+.4f}  y={pos[1]:+.4f}  z={pos[2]:+.4f}")
    print(f"  TCP oryantasyon   : R={rpy[0]:+.4f}  P={rpy[1]:+.4f}  Y={rpy[2]:+.4f}")

    # 2) Tüm açılar 0 — referans poz.
    q_zero = np.zeros(6)
    pos, rpy, _ = rk.forward_kinematics(q_zero)
    print("\n[Zero] q = [0, 0, 0, 0, 0, 0]")
    print(f"  TCP pozisyon (m)  : x={pos[0]:+.4f}  y={pos[1]:+.4f}  z={pos[2]:+.4f}")
    print(f"  TCP oryantasyon   : R={rpy[0]:+.4f}  P={rpy[1]:+.4f}  Y={rpy[2]:+.4f}")

    # 3) Limit aşımı testi — hata fırlatmalı.
    print("\n[Test] Limit aşımı (J1 = 5.0 rad) — ValueError beklenir:")
    try:
        rk.forward_kinematics(np.array([5.0, 0, 0, 0, 0, 0]))
        print("  HATA: ValueError fırlamadı, beklenmiyordu!")
    except ValueError as e:
        print(f"  OK — yakalandı: {str(e).splitlines()[0]}")

    print("\nFK modülü düzgün yüklendi.")
