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
                if len(data) < 50: break
                floats = struct.unpack('<12f', data[:48])
                for i in range(1, 4):
                    x, y, z = floats[i*3:i*3+3]
                    min_x, max_x = min(min_x, x), max(max_x, x)
                    min_y, max_y = min(min_y, y), max(max_y, y)
                    min_z, max_z = min(min_z, z), max(max_z, z)
            return (min_x, min_y, min_z), (max_x, max_y, max_z)
    except Exception as e: return str(e)

base = '/home/pipe/robot_ws/src/my_robot_description/meshes/'
for name in ['left_finger.STL', 'right_finger.STL']:
    b = stl_bounds(base + name)
    print(f'{name}: {b}')
    if isinstance(b, tuple):
        mi, ma = b
        print(f'  Center: {[(mi[i]+ma[i])/2 for i in range(3)]}')
