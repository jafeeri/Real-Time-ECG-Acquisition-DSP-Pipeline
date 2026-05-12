import os

# Files to ignore (binaries, git, etc)
ignore_ext = ['.zip', '.png', '.jpg', '.exe', '.dll', '.git', '.pyc']
output_file = "project_text.txt"

with open(output_file, 'w', encoding='utf-8') as f:
    for root, dirs, files in os.walk("."):
        for file in files:
            if not any(file.endswith(ext) for ext in ignore_ext):
                file_path = os.path.join(root, file)
                try:
                    with open(file_path, 'r', encoding='utf-8') as code_file:
                        f.write(f"\n--- FILE: {file_path} ---\n")
                        f.write(code_file.read())
                except:
                    continue
print("Done! Your whole project is now in project_text.txt")