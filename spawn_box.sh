#!/bin/bash
# Spawn a red box into the Gazebo simulation
#
# Kullanım: ./spawn_box.sh <X> <Y> <Z>
# Ornek:    ./spawn_box.sh 0.20 0.00 0.05

set -e

if [ $# -ne 3 ]; then
    echo "Kullanim: $0 <X> <Y> <Z>"
    echo "Ornek:    $0 0.20 0.00 0.05"
    exit 1
fi

X=$1
Y=$2
Z=$3

MODEL_NAME="true_red_box"
BOX_SIZE="0.05 0.05 0.05"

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

echo "Kirmizi kutu spawn ediliyor: X=${X}, Y=${Y}, Z=${Z}"

gz service -s /world/empty/create \
    --reqtype gz.msgs.EntityFactory \
    --reptype gz.msgs.Boolean \
    --timeout 3000 \
    --req "sdf: '$(echo "$SDF" | tr '\n' ' ' | sed "s/'/\\\\'/g")'" \
    || echo "Uyari: Servis cagrisi basarisiz veya zaten var"

echo "Kutu spawn tamamlandi."
