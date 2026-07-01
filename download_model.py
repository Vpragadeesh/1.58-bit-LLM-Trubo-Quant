import os
import requests
from tqdm import tqdm

repo_id = "microsoft/bitnet-b1.58-2B-4T-bf16"
mirror = "https://hf-mirror.com"
api_url = f"{mirror}/api/models/{repo_id}"

print("Fetching repository metadata...")
r = requests.get(api_url)
r.raise_for_status()
files = [f['rfilename'] for f in r.json()['siblings']]

print(f"Found {len(files)} files to download.")

for filename in files:
    url = f"{mirror}/{repo_id}/resolve/main/{filename}"
    local_path = filename
    
    # Create directories if needed
    os.makedirs(os.path.dirname(local_path) or '.', exist_ok=True)
    
    # Check if file already exists with the same size
    if os.path.exists(local_path):
        # We can make a request to check size
        with requests.get(url, stream=True) as r_check:
            if r_check.status_code == 200:
                expected_size = int(r_check.headers.get('content-length', 0))
                if os.path.getsize(local_path) == expected_size:
                    print(f"File {filename} already downloaded and matches size. Skipping.")
                    continue

    print(f"Downloading {filename}...")
    with requests.get(url, stream=True) as r_file:
        r_file.raise_for_status()
        total_size = int(r_file.headers.get('content-length', 0))
        
        with open(local_path, 'wb') as f, tqdm(
            desc=filename,
            total=total_size,
            unit='iB',
            unit_scale=True,
            unit_divisor=1024,
        ) as bar:
            for chunk in r_file.iter_content(chunk_size=8192):
                if chunk:
                    f.write(chunk)
                    bar.update(len(chunk))

print("All downloads completed successfully!")
