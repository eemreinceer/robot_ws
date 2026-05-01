import struct

def stl_bounds(filepath):
    try:
        with open(filepath, 'rb') as f:
            f.read(80)
            count = struct.unpack('<I', f.read(4))[0]
            
            min_x, min_y, min_z = float('inf'), float('inf'), float('inf')
            max_x, max_y, max_z = float('-inf'), float('-inf'), float('-inf')
            
            for _ in range(count):
                data = f.read(50)
                if not data or len(data) < 50: break
                floats = struct.unpack('<12f', data[:48])
                for i in range(1, 4):
                    x, y, z = floats[i*3:i*3+3]
                    if x < min_x: min_x = x
                    if x > max_x: max_x = x
                    if y < min_y: min_y = y
                    if y > max_y: max_y = y
                    if z < min_z: min_z = z
                    if z > max_z: max_z = z
            return (min_x, min_y, min_z), (max_x, max_y, max_z)
    except Exception as e:
        return str(e)

base = '/home/pipe/robot_ws/src/my_robot_description/meshes/'
for name in ['gripper_base.STL']:
    bounds = stl_bounds(base + name)
    print(f'{name}: {bounds}')
    if isinstance(bounds, tuple):
        min_v, max_v = bounds
        cx = (min_v[0] + max_v[0]) / 2.0
        cy = (min_v[1] + max_v[1]) / 2.0
        cz = (min_v[2] + max_v[2]) / 2.0
        print(f'Center: {cx}, {cy}, {cz}')
