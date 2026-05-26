import sys, json
try:
    with open('.cursor/debug-c472b8.log', 'r') as f:
        lines = f.readlines()[-2000:]
    for line in lines:
        try:
            d = json.loads(line)
            msg = d.get('message', '')
            loc = d.get('location', '')
            data = d.get('data', {})
            if 'calling compute_ik' in msg or 'compute_ik returned' in msg or 'MoveGroup action result' in msg or 'target pose transformed' in msg:
                print(f"[{loc}] {msg} -> {json.dumps(data)}")
        except: pass
except Exception as e:
    print(e)
