import cv2
import os

def resize_image(input_path: str, width: int, height: int, save_dir: str = None) -> str:
    """
    画像を指定サイズにリサイズし、保存する関数。

    Args:
        input_path (str): 元画像ファイルパス
        width (int): リサイズ後の幅
        height (int): リサイズ後の高さ
        save_dir (str, optional): 保存先フォルダ（指定なしなら元フォルダに保存）

    Returns:
        str: 保存したファイルのパス
    """
    image = cv2.imread(input_path)
    if image is None:
        raise FileNotFoundError(f"画像が見つかりません: {input_path}")

    resized = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)

    base_name = os.path.basename(input_path)
    name, ext = os.path.splitext(base_name)

    if save_dir is None:
        save_dir = os.path.dirname(input_path)
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    save_path = os.path.join(save_dir, f"{name}_resized{ext}")
    cv2.imwrite(save_path, resized)

    return save_path
