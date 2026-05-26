#!/bin/bash
# Spawn a red box into the Gazebo simulation
#
# Kullanım: ./spawn_box.sh <X> <Y> <Z>
# Ornek:    ./spawn_box.sh 0.20 0.00 0.05

set -e

if [ $# -lt 3 ] || [ $# -gt 6 ]; then
    echo "Kullanim: $0 <X> <Y> <Z> [SX SY SZ]"
    echo "  X Y Z   : model pose (m)"
    echo "  SX SY SZ: box size width depth height (m), default 0.05 each"
    echo "Ornek:    $0 0.20 0.00 0.05"
    echo "Ornek:    $0 0.20 0.00 0.05 0.08 0.06 0.04"
    exit 1
fi

X=$1
Y=$2
Z=$3
SX=${4:-0.05}
SY=${5:-0.05}
SZ=${6:-0.05}

MODEL_NAME="true_red_box"
BOX_SIZE="${SX} ${SY} ${SZ}"

SDF=$(cat <<EOF
<?xml version="1.0"?>
<sdf version="1.8">
  <model name="${MODEL_NAME}">
    <static>false</static>
    <pose>${X} ${Y} ${Z} 0 0 0</pose>
    <link name="link">
      <inertial>
        <mass>0.05</mass>
        <inertia>
          <ixx>0.000001</ixx>
          <ixy>0.0</ixy>
          <ixz>0.0</ixz>
          <iyy>0.000001</iyy>
          <iyz>0.0</iyz>
          <izz>0.000001</izz>
        </inertia>
      </inertial>
      <collision name="collision">
        <geometry>
          <box>
            <size>${BOX_SIZE}</size>
          </box>
        </geometry>
      </collision>
      <visual name="visual">
        <geometry>
          <box>
            <size>${BOX_SIZE}</size>
          </box>
        </geometry>
        <material>
          <ambient>1.0 0.0 0.0 1</ambient>
          <diffuse>1.0 0.0 0.0 1</diffuse>
          <specular>0.5 0.5 0.5 1</specular>
        </material>
      </visual>
    </link>
  </model>
</sdf>
EOF
)

echo "Eski kutu varsa siliniyor: ${MODEL_NAME}"
gz service -s /world/empty/remove \
    --reqtype gz.msgs.Entity \
    --reptype gz.msgs.Boolean \
    --timeout 2000 \
    --req "name: '${MODEL_NAME}', type: MODEL" \
    || true

echo "Kirmizi kutu spawn ediliyor: pose=(${X}, ${Y}, ${Z}) size=(${SX}, ${SY}, ${SZ}) m"

gz service -s /world/empty/create \
    --reqtype gz.msgs.EntityFactory \
    --reptype gz.msgs.Boolean \
    --timeout 3000 \
    --req "sdf: '$(echo "$SDF" | tr '\n' ' ' | sed "s/'/\\\\'/g")'" \
    || echo "Uyari: Servis cagrisi basarisiz veya zaten var"

echo "Kutu spawn tamamlandi."
