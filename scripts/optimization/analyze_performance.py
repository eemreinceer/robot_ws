import os
import re
import sys

def analyze_file(filepath):
    print(f"Analyzing {filepath}...")
    with open(filepath, 'r') as f:
        content = f.read()

    # Check for large message copies in callbacks (simplified)
    # Looking for callbacks that don't take shared pointers
    if filepath.endswith('.cpp'):
        if re.search(r'void\s+\w+\s*\(const\s+\w+::SharedPtr\s+msg\)', content):
            pass # Good: using SharedPtr
        elif re.search(r'void\s+\w+\s*\(const\s+\w+&\s+msg\)', content):
            print(f"  [POTENTIAL] Large message copy in {filepath}. Consider using SharedPtr for zero-copy.")

    # Check for SingleThreadedExecutor usage in multi-node launch
    if 'SingleThreadedExecutor' in content:
        print(f"  [INFO] Found SingleThreadedExecutor in {filepath}. Ensure this is intentional for performance.")

    # Check for high frequency timers
    timer_matches = re.findall(r'create_wall_timer\((\d+)\w*,', content)
    for match in timer_matches:
        if int(match) < 10: # less than 10ms (100Hz+)
            print(f"  [WARNING] High frequency timer found ({match}ms) in {filepath}. This may impact CPU usage.")

def main():
    src_dir = 'src'
    if not os.path.exists(src_dir):
        print(f"Error: {src_dir} directory not found.")
        return

    for root, dirs, files in os.walk(src_dir):
        for file in files:
            if file.endswith(('.cpp', '.py', '.hpp')):
                analyze_file(os.path.join(root, file))

if __name__ == "__main__":
    main()
