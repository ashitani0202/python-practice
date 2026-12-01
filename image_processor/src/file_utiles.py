import os

def rename_file(old_path, new_name):
    dir_name = os.path.dirname(old_path)
    ext = os.path.splitext(old_path)[1]
    new_path = os.path.join(dir_name, new_name + ext)
    os.rename(old_path, new_path)
    return new_path

def change_extension(file_path, new_ext):
    base = os.path.splitext(file_path)[0]
    new_path = base + new_ext
    os.rename(file_path, new_path)
    return new_path
