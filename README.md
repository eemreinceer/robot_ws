# 🤖 AI Robot Arm — Simülasyon Ortamı

UR5e robot kol ile Gazebo simülasyonunda kamera tabanlı kırmızı nesne tespiti ve otomatik pick-place sistemi.

---

## 📋 Sistem Gereksinimleri

| Bileşen | Versiyon |
|---------|----------|
| ROS2 | Jazzy |
| Gazebo | Harmonic (gz-sim) |
| MoveIt2 | Jazzy uyumlu |
| OpenCV | cv_bridge ile |
| Python | 3.12+ |

---

## 📁 Proje Yapısı

```
robot_ws/
├── ai_camera.sdf              # Gazebo kamera sensör modeli
├── ai_world.sdf               # Simülasyon dünyası (zemin + kamera)
├── red_box.sdf                 # Kırmızı kutu modeli (pick hedefi)
├── spawn_box.sh                # Kutu spawn scripti
├── start_simulation.sh         # Tek komutla simülasyon başlatma
├── src/
│   ├── ai_arm_control/         # 🧠 Ana kontrol paketi
│   │   ├── ai_arm_control/
│   │   │   ├── arm_controller.py    # MoveIt2 action client (durum makinesi)
│   │   │   ├── coordinator_node.py  # Vision↔Arm koordinatör
│   │   │   └── vision_node.py       # HSV nesne tespiti + tf2
│   │   ├── config/
│   │   │   └── ai_arm_params.yaml   # Tüm parametreler
│   │   └── launch/
│   │       ├── ai_arm_bringup.launch.py  # Sadece AI node'ları
│   │       └── gazebo_sim.launch.py      # Tam simülasyon
│   ├── Universal_Robots_ROS2_Description/  # UR robot URDF
│   ├── Universal_Robots_ROS2_Driver/       # UR driver + MoveIt config
│   ├── Universal_Robots_ROS2_GZ_Simulation/ # Gazebo simülasyon
│   └── ros2_controllers/                    # ROS2 controller'lar
```

---

## 🔨 Derleme (Build)

### İlk Kez Build

```bash
cd /home/pipe/robot_ws
source /opt/ros/jazzy/setup.bash
colcon build --symlink-install --cmake-args -DBUILD_TESTING=OFF --allow-overriding diff_drive_controller joint_state_broadcaster ros2_controllers
```

### Sadece AI Paketini Build

```bash
cd /home/pipe/robot_ws
source /opt/ros/jazzy/setup.bash
colcon build --packages-select ai_arm_control --symlink-install
```

### Simülasyon Paketini Build

```bash
cd /home/pipe/robot_ws
source /opt/ros/jazzy/setup.bash
colcon build --packages-select ur_simulation_gz --symlink-install
```

### Temiz Build (Sorun Olursa)

```bash
cd /home/pipe/robot_ws
rm -rf build/ install/ log/
source /opt/ros/jazzy/setup.bash
colcon build --symlink-install --cmake-args -DBUILD_TESTING=OFF --allow-overriding diff_drive_controller joint_state_broadcaster ros2_controllers
```

---

## 🚀 Simülasyonu Başlatma

### Yöntem 1: Tek Komut (Önerilen)

Tüm sistemi tek seferde başlatır:

```bash
cd /home/pipe/robot_ws
source install/setup.bash
./start_simulation.sh
```

### Yöntem 2: Launch Dosyası ile

```bash
cd /home/pipe/robot_ws
source install/setup.bash
export GZ_SIM_RESOURCE_PATH=$PWD/install/ur_simulation_gz/share/ur_simulation_gz/models
ros2 launch ai_arm_control gazebo_sim.launch.py
```

### Yöntem 3: Adım Adım (Debug için)

Her terminalde ayrı ayrı başlatın:

**Terminal 1 — Gazebo + Robot + Controller:**
```bash
cd /home/pipe/robot_ws && source install/setup.bash
export GZ_SIM_RESOURCE_PATH=$PWD/install/ur_simulation_gz/share/ur_simulation_gz/models
ros2 launch ur_simulation_gz ur_sim_control.launch.py \
  ur_type:=ur5e \
  world_file:=/home/pipe/robot_ws/ai_world.sdf \
  initial_joint_controller:=joint_trajectory_controller \
  launch_rviz:=false
```

**Terminal 2 — MoveIt:**
```bash
cd /home/pipe/robot_ws && source install/setup.bash
ros2 launch ur_moveit_config ur_moveit.launch.py \
  ur_type:=ur5e \
  use_sim_time:=true \
  launch_rviz:=true
```

**Terminal 3 — AI Node'ları:**
```bash
cd /home/pipe/robot_ws && source install/setup.bash
ros2 launch ai_arm_control ai_arm_bringup.launch.py
```

**Terminal 4 — Kırmızı Kutu Spawn:**
```bash
cd /home/pipe/robot_ws
./spawn_box.sh 0.4 0.0 1.5
```

---

## 🎮 Kontrol ve İzleme

### Topic'leri İzleme

```bash
# Tüm aktif topic'leri listele
ros2 topic list

# Arm controller durumu
ros2 topic echo /arm_status

# Coordinator durumu
ros2 topic echo /coordinator_status

# Vision durumu
ros2 topic echo /vision_status

# Tespit edilen nesne pozisyonu
ros2 topic echo /detected_object

# Kamera görüntüsü gelip gelmediğini kontrol et
ros2 topic hz /wrist_camera/image_raw
```

### Manuel Hedef Gönderme

```bash
# Robot kola manuel pozisyon hedefi gönder
ros2 topic pub --once /target_pose geometry_msgs/msg/PoseStamped \
  "{header: {frame_id: 'base_link'}, \
    pose: {position: {x: 0.4, y: 0.2, z: 0.3}, \
           orientation: {w: 1.0}}}"
```

### Kutu Yeniden Spawn

```bash
# Kutuyu istenen koordinata bırak
./spawn_box.sh 0.5 0.1 1.5
```

### Controller Durumu

```bash
# Aktif controller'ları listele
ros2 control list_controllers

# Joint durumlarını gör
ros2 topic echo /joint_states --once
```

### Node'ları Kontrol

```bash
# Çalışan node'ları listele
ros2 node list

# Bir node'un parametrelerini gör
ros2 param list /vision_node
ros2 param get /vision_node camera_topic

# Parametreyi runtime'da değiştir
ros2 param set /coordinator_node confirmation_count 3
```

---

## 🛑 Simülasyonu Durdurma

```bash
# Tüm ROS2 process'lerini durdur
pkill -f ros2
pkill -f gz
pkill -f ruby     # Gazebo GUI process

# veya sadece belirli node'ları durdur
ros2 lifecycle set /arm_controller_node shutdown
```

---

## ⚙️ Parametre Ayarları

Tüm parametreler `src/ai_arm_control/config/ai_arm_params.yaml` dosyasında:

### Vision Parametreleri
| Parametre | Varsayılan | Açıklama |
|-----------|-----------|----------|
| `camera_topic` | `/wrist_camera/image_raw` | Kamera topic'i |
| `hsv_lower_h` / `hsv_upper_h` | `0` / `20` | Kırmızı renk H aralığı |
| `hsv_lower_s` | `50` | Minimum doygunluk |
| `min_contour_area` | `50` | Minimum tespit alanı (px²) |
| `ground_plane_z` | `0.025` | Zemin yüksekliği (m) |

### Arm Controller Parametreleri
| Parametre | Varsayılan | Açıklama |
|-----------|-----------|----------|
| `planning_group` | `ur_manipulator` | MoveIt planlama grubu |
| `planning_attempts` | `10` | Planlama deneme sayısı |
| `planning_time` | `5.0` | Max planlama süresi (s) |
| `move_timeout` | `60.0` | Hareket timeout (s) |

### Coordinator Parametreleri
| Parametre | Varsayılan | Açıklama |
|-----------|-----------|----------|
| `confirmation_count` | `2` | Nesne onay sayısı |
| `confirmation_tolerance` | `0.05` | Tutarlılık toleransı (m) |
| `detection_timeout` | `10.0` | Tespit timeout (s) |
| `cooldown_seconds` | `3.0` | Görev arası bekleme (s) |
| `auto_restart` | `true` | Otomatik yeniden başlama |

---

## 🔄 Sistem Akışı

```
┌──────────┐    /wrist_camera     ┌──────────┐   /detected_object   ┌─────────────┐
│  Gazebo   │ ──────────────────► │  Vision  │ ──────────────────► │ Coordinator │
│  Kamera   │    image_raw        │  Node    │   PoseStamped       │    Node     │
└──────────┘                      └──────────┘                      └──────┬──────┘
                                                                          │
                                                                 /target_pose
                                                                          │
┌──────────┐   /move_group        ┌──────────┐                    ┌───────▼──────┐
│  MoveIt  │ ◄─────────────────── │   Arm    │ ◄────────────────  │   Arm        │
│  Server  │   Action             │Controller│   PoseStamped      │  Controller  │
└──────────┘                      └──────────┘                    └──────────────┘
                                       │
                                  /arm_status
                                       │
                                       ▼
                                 ┌─────────────┐
                                 │ Coordinator  │ (hareket sonucunu izler)
                                 │    Node      │
                                 └─────────────┘
```

**Durum Akışı:**
`IDLE → DETECTING → CONFIRMING → MOVING → GRABBING → LIFTING → COMPLETED → IDLE`

---

## 🐛 Sorun Giderme

### Gazebo Açılmıyor
```bash
# Eski Gazebo process'lerini temizle
pkill -9 gz
pkill -9 ruby
# Tekrar başlat
./start_simulation.sh
```

### MoveIt Action Server Bulunamıyor
```bash
# move_group node'unun çalıştığını kontrol et
ros2 node list | grep move_group
# Action server'ı kontrol et
ros2 action list | grep move_group
```

### Kamera Görüntüsü Gelmiyor
```bash
# Bridge çalışıyor mu?
ros2 node list | grep camera_bridge
# Gazebo topic'lerini kontrol et
gz topic -l | grep camera
```

### Controller Başlamıyor
```bash
# Controller manager durumu
ros2 control list_controllers
# Joint trajectory controller'ı manuel başlat
ros2 control switch_controllers \
  --activate joint_trajectory_controller \
  --deactivate scaled_joint_trajectory_controller
```

### Robot Hareket Etmiyor
```bash
# 1. Arm status'u kontrol et
ros2 topic echo /arm_status --once
# 2. Coordinator durumunu kontrol et
ros2 topic echo /coordinator_status --once
# 3. Joint states gelip gelmediğini kontrol et
ros2 topic hz /joint_states
```
