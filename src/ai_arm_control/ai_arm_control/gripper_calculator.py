"""
Gripper Calculator
==================
Nesne boyutuna gore paralel gripper acikligini hesaplar.

Gripper geometrisi (STL analizinden):
- L = ~0.065 m  (pivot'tan uca projected mesafe, x-y duzleminde)
- base_offset = ~0.025 m  (iki joint origin arasi y-ekseni mesafesi)
- theta_neutral = 0.0873 rad (5 deg, kapali pozisyon)
- theta_open = -0.6981 rad (-40 deg, acik pozisyon)

Aci acikligi araligi:
  theta = 0.0873 rad  -> span ≈ 0.038 m (tam kapali)
  theta = -0.6981 rad -> span ≈ 0.095 m (tam acik)

Formul (lineer interpolasyon, basit ve kararli):
  span(theta) = span_closed + (span_open - span_closed)
                * (theta_closed - theta) / (theta_closed - theta_open)

Ters:
  theta = theta_closed - (span - span_closed)
          * (theta_closed - theta_open) / (span_open - span_closed)
"""

import math

# Gripper geometrisi sabitleri (metre, radian)
_GRIPPER_SPAN_CLOSED = 0.038   # theta=0.0873  => ~3.8 cm
_GRIPPER_SPAN_OPEN = 0.095     # theta=-0.6981 => ~9.5 cm
_THETA_CLOSED = 0.0873         # rad (5 deg)
_THETA_OPEN = -0.6981          # rad (-40 deg)

_GRIPPER_SLOPE = (_THETA_CLOSED - _THETA_OPEN) / (_GRIPPER_SPAN_OPEN - _GRIPPER_SPAN_CLOSED)


def span_to_joint_angle(span_m: float) -> float:
    """
    Hedef acikliga (metre) gore gripper joint acisini (radyan) hesapla.

    Parametreler
    ----------
    span_m : float
        Iki parmak arasi istenen mesafe (metre).

    Dondurur
    -------
    float
        Her iki Gripper_joint icin hedef aci (radyan).
        [-0.6981, 0.0873] araligina clamp edilmis.
    """
    theta = _THETA_CLOSED - (span_m - _GRIPPER_SPAN_CLOSED) * _GRIPPER_SLOPE
    return float(max(_THETA_OPEN, min(_THETA_CLOSED, theta)))


def object_width_to_gripper_angle(
    object_width_m: float,
    safety_margin_m: float = 0.005,
) -> float:
    """
    Nesne genisligine gore guvenli kavrama acisini hesapla.

    Parametreler
    ----------
    object_width_m : float
        Nesnenin x-y duzlemindeki genisligi (metre).
    safety_margin_m : float, default 0.005
        Kavrama payi (metre). Varsayilan 5 mm.

    Dondurur
    -------
    float
        Gripper joint hedef acisi (radyan).
    """
    target_span = object_width_m + safety_margin_m
    return span_to_joint_angle(target_span)


def joint_angle_to_span(theta: float) -> float:
    """
    Verilen joint acisina gore parmaklar arasi acikligi hesapla.

    Parametreler
    ----------
    theta : float
        Gripper joint acisi (radyan).

    Dondurur
    -------
    float
        Parmaklar arasi mesafe (metre).
    """
    theta_clamped = max(_THETA_OPEN, min(_THETA_CLOSED, theta))
    span = _GRIPPER_SPAN_CLOSED + (_THETA_CLOSED - theta_clamped) / _GRIPPER_SLOPE
    return float(span)


def compute_gripper_steps(
    current_theta: float,
    target_theta: float,
    num_steps: int = 5,
) -> list:
    """
    Adaptif kavrama icin adim adim joint aci listesi olustur.

    Parametreler
    ----------
    current_theta : float
        Mevcut gripper acisi.
    target_theta : float
        Hedef gripper acisi.
    num_steps : int
        Adim sayisi.

    Dondurur
    -------
    list[float]
        Her adimdaki hedef acilar.
    """
    steps = []
    for i in range(1, num_steps + 1):
        t = current_theta + (target_theta - current_theta) * i / num_steps
        t = max(_THETA_OPEN, min(_THETA_CLOSED, t))
        steps.append(float(t))
    return steps
