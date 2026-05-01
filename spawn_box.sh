#!/bin/bash
# AI Robot Arm - Nesne Spawn Betiği

if [ "$#" -ne 3 ]; then
    echo "Kullanım: ./spawn_box.sh <x> <y> <z>"
    echo "Örnek: ./spawn_box.sh 0.4 0.2 0.5"
    exit 1
fi

X=$1
Y=$2
Z=$3

WS=/home/pipe/robot_ws
WORLD_NAME="empty" # ai_world.sdf içindeki dünya adı

echo "📦 Kırmızı kutu ($X, $Y, $Z) konumuna bırakılıyor..."

# Varsa eski kutuyu kaldır
gz service -s /world/$WORLD_NAME/remove \
    --reqtype gz.msgs.Entity \
    --reptype gz.msgs.Boolean \
    --req "name: 'true_red_box', type: MODEL" > /dev/null 2>&1 || true

# Biraz bekle
sleep 0.5

# Yeni kutuyu oluştur
ros2 run ros_gz_sim create \
    -world $WORLD_NAME \
    -file $WS/red_box.sdf \
    -name true_red_box \
    -x $X -y $Y -z $Z

echo "✅ Kutu başarıyla oluşturuldu."
