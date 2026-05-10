#!/bin/bash
# AI Robot Arm - Nesne Spawn Betiği (Workspace Doğrulamalı)
#
# Kullanım: ./spawn_box.sh <x> <y> <z>
# Örnek: ./spawn_box.sh 0.4 0.2 0.5
#
# Özellikler:
#   - 3 Aşamalı workspace doğrulama (robot fiziksel erişim alanı)
#   - Renkli terminal uyarıları (ROS2 loglarına gitmez)
#   - Robot durumu kontrolü ve gerekirse reset
#   - Tutarlı Gazebo transport kullanımı

set -euo pipefail

# ------------------------------------------------------------------
# Renkli çıktı yardımcıları (stderr üzerinden -> ROS2 loglarına gitmez)
# ------------------------------------------------------------------
RED='\033[91m'
GREEN='\033[92m'
YELLOW='\033[93m'
CYAN='\033[96m'
RESET='\033[0m'

error() { printf "${RED}❌ %s${RESET}\n" "$1" >&2; }
warn()  { printf "${YELLOW}⚠️  %s${RESET}\n" "$1" >&2; }
info()  { printf "${CYAN}ℹ️  %s${RESET}\n" "$1" >&2; }
success() { printf "${GREEN}✅ %s${RESET}\n" "$1" >&2; }
suggest() { printf "${YELLOW}💡 %s${RESET}\n" "$1" >&2; }

# ------------------------------------------------------------------
# Parametre kontrolü
# ------------------------------------------------------------------

if [ "$#" -ne 3 ]; then
    error "Kullanım: ./spawn_box.sh <x> <y> <z>"
    suggest "Örnek: ./spawn_box.sh 0.4 0.0 0.5"
    exit 1
fi

X=$1
Y=$2
Z=$3

WS=/home/pipe/projects/robot_ws
WORLD_NAME="empty"
MODEL_NAME="true_red_box"

# ------------------------------------------------------------------
# Robot Workspace Parametreleri (Forward Kinematik + Monte Carlo)
# ------------------------------------------------------------------
# NOT: Bu değerler URDF'deki gerçek joint origin'lerden hesaplanmıştır.
#      scripts/calculate_workspace.py ile doğrulanmıştır.

# Joint_2 referans noktası (base_link frame, metre)
BASE_X=0.111
BASE_Y=0.118
BASE_Z=0.244

# Link uzunlukları (URDF origin'lerden hesaplanmış)
L1=0.300  # Joint_2 → Joint_3 (üst kol)
L2=0.247  # Joint_3 → Joint_4 (önyüz kol)
L3=0.264  # Joint_4 → TCP (bilek + tutucu)

# Aşama 1: Basit kutu sınırları (Monte Carlo workspace analizinden)
# Güvenlik paylı: gerçek sınırların içinde tutarlı IK garantisi
MIN_X=0.10
MAX_X=0.35
MIN_Y=-0.20
MAX_Y=0.20
MIN_Z=0.05
MAX_Z=0.38

# Aşama 2: 3D Mesafe sınırları (Joint_2 merkezli küre)
R_MIN=0.10   # Çok yakın: tutucu tabana çarpar
R_MAX=0.48   # URDF hesaplamasına göre max erişim ~0.48m

# Aşama 3: Geometrik workspace (6-DOF toplam erişim)
R_MIN_PLANAR=$(echo "$L1 - $L2" | bc -l)
R_MAX_PLANAR=$(echo "$L1 + $L2 + $L3" | bc -l)

# ------------------------------------------------------------------
# 1. THREE-STAGE WORKSPACE VALIDATION
# ------------------------------------------------------------------

validate_workspace() {
    local x=$1
    local y=$2
    local z=$3
    local dx dy dz r_total
    local failed=0
    local stage=""
    local reason=""
    local suggestion=""

    info "Workspace doğrulaması başlatılıyor..."
    info "Koordinat: ($x, $y, $z)"

    # --- AŞAMA 1: Basit Kutu Sınırları ---
    stage="Aşama 1 (Kutu Sınırları)"
    
    if (( $(echo "$x < $MIN_X" | bc -l) )); then
        failed=1
        reason="x=$x < minimum $MIN_X"
        suggestion="Robot kolu hemen önündeki nesnelere ulaşamaz."
    elif (( $(echo "$x > $MAX_X" | bc -l) )); then
        failed=1
        reason="x=$x > maksimum $MAX_X"
        suggestion="Robot kolu bu mesafeye uzanamaz."
    elif (( $(echo "$y < $MIN_Y" | bc -l) )); then
        failed=1
        reason="y=$y < minimum $MIN_Y"
        suggestion="Robot kolu bu kadar sola uzanamaz."
    elif (( $(echo "$y > $MAX_Y" | bc -l) )); then
        failed=1
        reason="y=$y > maksimum $MAX_Y"
        suggestion="Robot kolu bu kadar sağa uzanamaz."
    elif (( $(echo "$z < $MIN_Z" | bc -l) )); then
        failed=1
        reason="z=$z < minimum $MIN_Z"
        suggestion="Tutucu yere çarpar."
    elif (( $(echo "$z > $MAX_Z" | bc -l) )); then
        failed=1
        reason="z=$z > maksimum $MAX_Z"
        suggestion="Robot kolu bu yüksekliğe ulaşamaz."
    fi

    if [ "$failed" -eq 1 ]; then
        print_validation_error "$stage" "$reason" "$suggestion"
        return 1
    fi
    info "  ✅ Aşama 1 geçildi: x=[$MIN_X, $MAX_X], y=[$MIN_Y, $MAX_Y], z=[$MIN_Z, $MAX_Z]"

    # --- AŞAMA 2: Mesafe Kontrolü ---
    stage="Aşama 2 (Mesafe Kontrolü)"
    
    dx=$(echo "$x - $BASE_X" | bc -l)
    dy=$(echo "$y - $BASE_Y" | bc -l)
    dz=$(echo "$z - $BASE_Z" | bc -l)
    r_total=$(echo "scale=6; sqrt($dx*$dx + $dy*$dy + $dz*$dz)" | bc -l)

    if (( $(echo "$r_total < $R_MIN" | bc -l) )); then
        failed=1
        reason="r_total=${r_total}m < minimum ${R_MIN}m"
        suggestion="Çok yakın! Robot kolu kendi altındaki nesnelere ulaşamaz."
    elif (( $(echo "$r_total > $R_MAX" | bc -l) )); then
        failed=1
        reason="r_total=${r_total}m > maksimum ${R_MAX}m"
        suggestion="Çok uzak! Robot kolu bu mesafeye uzanamaz."
    fi

    if [ "$failed" -eq 1 ]; then
        print_validation_error "$stage" "$reason" "$suggestion"
        info "   r_total=${r_total}m, izin verilen=[$R_MIN, $R_MAX]"
        return 1
    fi
    info "  ✅ Aşama 2 geçildi: r_total=${r_total}m (izin verilen: [$R_MIN, $R_MAX])"

    # --- AŞAMA 3: Geometrik Workspace (Planar 2R) ---
    stage="Aşama 3 (Geometrik Workspace)"
    
    if (( $(echo "$r_total < $R_MIN_PLANAR" | bc -l) )); then
        failed=1
        reason="r_total=${r_total}m < r_min_planar=${R_MIN_PLANAR}m"
        suggestion="Kör nokta! Joint_2 ve Joint_3 bu açıya ulaşamaz."
    elif (( $(echo "$r_total > $R_MAX_PLANAR" | bc -l) )); then
        failed=1
        reason="r_total=${r_total}m > r_max_planar=${R_MAX_PLANAR}m"
        suggestion="Erişim dışı! İki eklemin toplam uzunluğunu aşıyor."
    fi

    if [ "$failed" -eq 1 ]; then
        print_validation_error "$stage" "$reason" "$suggestion"
        info "   L1=${L1}m, L2=${L2}m, r_min_planar=${R_MIN_PLANAR}m, r_max_planar=${R_MAX_PLANAR}m"
        return 1
    fi
    info "  ✅ Aşama 3 geçildi: r_total=${r_total}m (6-DOF reach: [$R_MIN_PLANAR, $R_MAX_PLANAR])"

    success "3/3 Aşama geçildi: ($x, $y, $z) workspace içinde."
    return 0
}

print_validation_error() {
    local stage=$1
    local reason=$2
    local suggestion=$3
    
    error "HATA: Koordinat workspace dışında!"
    info "   Girdiğiniz: ($X, $Y, $Z)"
    info "   $stage"
    info "   Sorun: $reason"
    info "   Açıklama: $suggestion"
    suggest "Öneri: ./spawn_box.sh 0.20 0.00 0.05 kullanmayı deneyin."
    suggest "İzin verilen alan: x=[$MIN_X, $MAX_X], y=[$MIN_Y, $MAX_Y], z=[$MIN_Z, $MAX_Z]"
}

# ------------------------------------------------------------------
# 2. WORKSPACE DOĞRULAMA
# ------------------------------------------------------------------

if ! validate_workspace "$X" "$Y" "$Z"; then
    exit 1
fi

# ------------------------------------------------------------------
# 3. ROBOT DURUMU KONTROLÜ
# ------------------------------------------------------------------

get_coordinator_state() {
    local state
    state=$(timeout 2 ros2 topic echo /coordinator_status --once 2>/dev/null | grep -o 'data: .*' | cut -d' ' -f2 || true)
    if [ -z "$state" ]; then
        echo "UNKNOWN"
    else
        echo "$state"
    fi
}

info "Robot durumu kontrol ediliyor..."

ROBOT_STATE=$(get_coordinator_state)
info "   Mevcut durum: $ROBOT_STATE"

if [ "$ROBOT_STATE" != "IDLE" ] && [ "$ROBOT_STATE" != "UNKNOWN" ]; then
    warn "Robot meşgul ($ROBOT_STATE). Görev sonlandırılıyor..."
    
    # Gripper'ı aç
    ros2 topic pub --once /gripper/command std_msgs/msg/String '{data: "open"}' >/dev/null 2>&1 || true
    
    # Home pozisyonuna git
    ros2 topic pub --once /target_pose geometry_msgs/msg/PoseStamped \
        '{header: {frame_id: "world"}, pose: {position: {x: 0.40, y: 0.00, z: 0.25}, orientation: {x: 0.0, y: 1.0, z: 0.0, w: 0.0}}}' \
        >/dev/null 2>&1 || true
    
    info "   Home pozisyonuna gidiliyor, gripper açılıyor..."
    sleep 3
    info "   Reset tamamlandı."
else
    info "Robot IDLE durumunda."
fi

# ------------------------------------------------------------------
# 4. ESKİ MODELİ KALDIR
# ------------------------------------------------------------------

check_model_exists() {
    local model="$1"
    local output
    output=$(gz model -m "$model" -p 2>&1) || true
    if echo "$output" | grep -q "Pose"; then
        return 0
    else
        return 1
    fi
}

info "Eski $MODEL_NAME kaldırılıyor..."

if check_model_exists "$MODEL_NAME"; then
    gz service -s /world/$WORLD_NAME/remove \
        --reqtype gz.msgs.Entity \
        --reptype gz.msgs.Boolean \
        --req "name: '$MODEL_NAME', type: MODEL" >/dev/null 2>&1 || true
    
    info "   Model kaldırılıyor..."
    for i in {1..10}; do
        sleep 0.5
        if ! check_model_exists "$MODEL_NAME"; then
            success "Eski model kaldırıldı."
            break
        fi
        if [ "$i" -eq 10 ]; then
            warn "Eski model hâlâ görünüyor, devam ediliyor..."
        fi
    done
else
    info "Eski model zaten yok."
fi

# ------------------------------------------------------------------
# 5. YENİ MODELİ OLUŞTUR
# ------------------------------------------------------------------

info "Yeni $MODEL_NAME ($X, $Y, $Z) konumuna oluşturuluyor..."

gz service -s /world/$WORLD_NAME/create \
    --reqtype gz.msgs.EntityFactory \
    --reptype gz.msgs.Boolean \
    --req "sdf_filename: '$WS/red_box.sdf', name: '$MODEL_NAME', pose: {position: {x: $X, y: $Y, z: $Z}}" \
    >/dev/null 2>&1 || true

info "   Model oluşturuluyor..."
for i in {1..20}; do
    sleep 0.5
    if check_model_exists "$MODEL_NAME"; then
        success "Kutu başarıyla oluşturuldu."
        info "   Konum: ($X, $Y, $Z)"
        exit 0
    fi
    if [ "$i" -eq 20 ]; then
        error "HATA: Model oluşturulamadı!"
        exit 1
    fi
done
