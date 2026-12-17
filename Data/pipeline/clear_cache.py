import os
import glob

cache_dirs = [
    os.path.expanduser('~/.cache/yfinance'),
    os.path.expanduser('~/.yfinance'),
    os.path.expanduser('~/.local/share/yfinance')
]

found = False
for d in cache_dirs:
    if os.path.exists(d):
        print(f'Found cache dir: {d}')
        files = glob.glob(os.path.join(d, '*.db'))
        print(f'  Found {len(files)} database files')
        for f in files:
            try:
                os.remove(f)
                print(f'    Removed: {os.path.basename(f)}')
            except Exception as e:
                print(f'    Failed to remove {os.path.basename(f)}: {e}')
        found = True

if found:
    print('Cache cleared successfully!')
else:
    print('No cache files found')
