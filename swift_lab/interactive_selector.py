"""
交互式选择器

支持选择：
- Checkpoint: 分层选择（先选模型目录，再选版本目录）
- 模型: 从预定义列表选择
- 测试集: 从 dataset/NAIVE 目录选择 .jsonl 文件

使用上下键选择，显示文件夹/文件的最后修改时间
"""

import os
import sys
import tty
import termios
from pathlib import Path
from datetime import datetime
from typing import List, Optional, Tuple, Union


# 预定义的模型列表
AVAILABLE_MODELS = [
    "Qwen/Qwen3-VL-2B-Instruct",
    "Qwen/Qwen3-VL-4B-Instruct",
    "Qwen/Qwen3-VL-8B-Instruct",
    "Qwen/Qwen3-VL-32B-Instruct",
    "llava-hf/llava-1.5-7b-hf",
]


def get_dirs_with_mtime(parent: Path) -> List[Tuple[Path, datetime]]:
    """
    获取目录下所有子目录及其修改时间

    返回: [(路径, 修改时间), ...] 按修改时间降序排列
    """
    if not parent.exists():
        return []

    dirs = []
    for item in parent.iterdir():
        if item.is_dir():
            mtime = datetime.fromtimestamp(item.stat().st_mtime)
            dirs.append((item, mtime))

    # 按修改时间降序排列（最新的在前）
    dirs.sort(key=lambda x: x[1], reverse=True)
    return dirs


def get_files_with_mtime(parent: Path, suffix: str = ".jsonl") -> List[Tuple[Path, datetime]]:
    """
    获取目录下所有指定后缀的文件及其修改时间

    返回: [(路径, 修改时间), ...] 按修改时间降序排列
    """
    if not parent.exists():
        return []

    files = []
    for item in parent.iterdir():
        if item.is_file() and item.suffix == suffix:
            mtime = datetime.fromtimestamp(item.stat().st_mtime)
            files.append((item, mtime))

    # 按修改时间降序排列（最新的在前）
    files.sort(key=lambda x: x[1], reverse=True)
    return files


def format_time_ago(dt: datetime) -> str:
    """格式化时间为相对时间"""
    now = datetime.now()
    diff = now - dt

    if diff.days > 0:
        return f"{diff.days}天前"
    elif diff.seconds >= 3600:
        hours = diff.seconds // 3600
        return f"{hours}小时前"
    elif diff.seconds >= 60:
        minutes = diff.seconds // 60
        return f"{minutes}分钟前"
    else:
        return "刚刚"


def format_file_size(size_bytes: int) -> str:
    """格式化文件大小"""
    if size_bytes < 1024:
        return f"{size_bytes} B"
    elif size_bytes < 1024 * 1024:
        return f"{size_bytes / 1024:.1f} KB"
    elif size_bytes < 1024 * 1024 * 1024:
        return f"{size_bytes / (1024 * 1024):.1f} MB"
    else:
        return f"{size_bytes / (1024 * 1024 * 1024):.1f} GB"


def get_key() -> str:
    """读取单个按键"""
    fd = sys.stdin.fileno()
    old_settings = termios.tcgetattr(fd)
    try:
        tty.setraw(fd)
        ch = sys.stdin.read(1)
        if ch == '\x1b':  # ESC 序列
            ch2 = sys.stdin.read(1)
            if ch2 == '[':
                ch3 = sys.stdin.read(1)
                if ch3 == 'A':
                    return 'UP'
                elif ch3 == 'B':
                    return 'DOWN'
        elif ch == '\r' or ch == '\n':
            return 'ENTER'
        elif ch == 'q' or ch == '\x03':  # q 或 Ctrl+C
            return 'QUIT'
        elif ch == 'j':
            return 'DOWN'
        elif ch == 'k':
            return 'UP'
        return ch
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)


def clear_lines(n: int):
    """清除 n 行"""
    for _ in range(n):
        sys.stdout.write('\x1b[1A')  # 上移一行
        sys.stdout.write('\x1b[2K')  # 清除该行
    sys.stdout.flush()


def interactive_select_with_time(
    items: List[Tuple[Path, datetime]],
    title: str,
    show_name_only: bool = True,
    show_size: bool = False
) -> Optional[Path]:
    """
    交互式选择（带时间显示）

    Args:
        items: [(路径, 修改时间), ...]
        title: 选择界面标题
        show_name_only: 是否只显示名称（而非完整路径）
        show_size: 是否显示文件大小

    Returns:
        选中的路径，或 None（如果取消）
    """
    if not items:
        print("❌ 没有找到任何选项")
        return None

    selected = 0
    page_size = 10

    def render():
        """渲染选择界面"""
        lines = []
        lines.append("=" * 70)
        lines.append(f"📁 {title}")
        lines.append("   ↑/↓ 或 j/k 移动, Enter 确认, q 取消")
        lines.append("=" * 70)

        # 计算当前页
        start = (selected // page_size) * page_size
        end = min(start + page_size, len(items))

        for i in range(start, end):
            item_path, mtime = items[i]
            # 显示名称
            display_name = item_path.name if show_name_only else str(item_path)
            time_str = mtime.strftime("%Y-%m-%d %H:%M")
            time_ago = format_time_ago(mtime)

            # 文件大小信息
            size_info = ""
            if show_size and item_path.is_file():
                size_info = f" [{format_file_size(item_path.stat().st_size)}]"

            if i == selected:
                prefix = "▶ "
                # 高亮显示
                line = f"\x1b[1;36m{prefix}{display_name}{size_info}\x1b[0m"
                time_line = f"   \x1b[33m{time_str} ({time_ago})\x1b[0m"
            else:
                prefix = "  "
                line = f"{prefix}{display_name}{size_info}"
                time_line = f"   \x1b[90m{time_str} ({time_ago})\x1b[0m"

            lines.append(line)
            lines.append(time_line)

        lines.append("-" * 70)
        lines.append(f"显示 {start+1}-{end}/{len(items)} 项")

        return lines

    # 首次渲染
    lines = render()
    for line in lines:
        print(line)

    while True:
        key = get_key()

        if key == 'UP':
            if selected > 0:
                selected -= 1
        elif key == 'DOWN':
            if selected < len(items) - 1:
                selected += 1
        elif key == 'ENTER':
            # 清除选择界面
            clear_lines(len(lines))
            return items[selected][0]
        elif key == 'QUIT':
            clear_lines(len(lines))
            return None
        else:
            continue

        # 重新渲染
        clear_lines(len(lines))
        lines = render()
        for line in lines:
            print(line)

    return None


def interactive_select_simple(
    items: List[str],
    title: str,
    descriptions: Optional[List[str]] = None
) -> Optional[str]:
    """
    简单交互式选择（无时间显示，用于模型选择等）

    Args:
        items: 选项列表
        title: 选择界面标题
        descriptions: 可选的描述列表

    Returns:
        选中的选项，或 None（如果取消）
    """
    if not items:
        print("❌ 没有找到任何选项")
        return None

    selected = 0
    page_size = 10

    def render():
        """渲染选择界面"""
        lines = []
        lines.append("=" * 70)
        lines.append(f"🔧 {title}")
        lines.append("   ↑/↓ 或 j/k 移动, Enter 确认, q 取消")
        lines.append("=" * 70)

        # 计算当前页
        start = (selected // page_size) * page_size
        end = min(start + page_size, len(items))

        for i in range(start, end):
            item = items[i]
            desc = descriptions[i] if descriptions and i < len(descriptions) else ""

            if i == selected:
                prefix = "▶ "
                # 高亮显示
                line = f"\x1b[1;36m{prefix}{item}\x1b[0m"
                if desc:
                    lines.append(line)
                    lines.append(f"   \x1b[33m{desc}\x1b[0m")
                else:
                    lines.append(line)
            else:
                prefix = "  "
                line = f"{prefix}{item}"
                if desc:
                    lines.append(line)
                    lines.append(f"   \x1b[90m{desc}\x1b[0m")
                else:
                    lines.append(line)

        lines.append("-" * 70)
        lines.append(f"显示 {start+1}-{end}/{len(items)} 项")

        return lines

    # 首次渲染
    lines = render()
    for line in lines:
        print(line)

    while True:
        key = get_key()

        if key == 'UP':
            if selected > 0:
                selected -= 1
        elif key == 'DOWN':
            if selected < len(items) - 1:
                selected += 1
        elif key == 'ENTER':
            # 清除选择界面
            clear_lines(len(lines))
            return items[selected]
        elif key == 'QUIT':
            clear_lines(len(lines))
            return None
        else:
            continue

        # 重新渲染
        clear_lines(len(lines))
        lines = render()
        for line in lines:
            print(line)

    return None


def select_checkpoint(base_dir: str = "checkpoints") -> Optional[str]:
    """
    分层交互式选择 checkpoint

    先询问是否需要加载 checkpoint，若需要则：
    第一层：选择模型目录
    第二层：选择版本目录
    第三层：选择 checkpoint 目录

    Args:
        base_dir: checkpoint 根目录

    Returns:
        选中的 checkpoint 路径字符串，或 None（不使用 checkpoint）
    """
    # 先询问是否需要加载 checkpoint
    print("\n🔧 是否加载 LoRA Checkpoint?")
    use_ckpt = interactive_select_simple(
        ["是，选择 Checkpoint", "否，使用基座模型"],
        title="是否加载 Checkpoint",
        descriptions=["加载微调后的 LoRA 权重", "直接使用原始基座模型"]
    )

    if use_ckpt == "否，使用基座模型" or use_ckpt is None:
        print("✓ 将使用基座模型（不加载 Checkpoint）")
        return None

    # 用户选择加载 checkpoint，继续选择流程
    base_path = Path(base_dir)

    if not base_path.exists():
        print(f"❌ 目录不存在: {base_dir}")
        return None

    # 第一层：选择模型目录
    print(f"\n🔍 扫描 {base_dir} 目录...")
    model_dirs = get_dirs_with_mtime(base_path)

    if not model_dirs:
        print(f"❌ 在 {base_dir} 目录下没有找到任何模型目录")
        return None

    print(f"✓ 找到 {len(model_dirs)} 个模型目录\n")

    selected_model = interactive_select_with_time(
        model_dirs,
        title="选择 Checkpoint 模型目录",
        show_name_only=True
    )

    if not selected_model:
        print("✓ 将使用基座模型（不加载 Checkpoint）")
        return None

    print(f"✓ 已选择模型: {selected_model.name}\n")

    # 第二层：选择版本目录
    version_dirs = get_dirs_with_mtime(selected_model)

    if not version_dirs:
        print(f"❌ 在 {selected_model} 目录下没有找到任何版本目录")
        return None

    print(f"✓ 找到 {len(version_dirs)} 个版本目录\n")

    selected_version = interactive_select_with_time(
        version_dirs,
        title=f"选择版本 ({selected_model.name})",
        show_name_only=True
    )

    if not selected_version:
        print("✓ 将使用基座模型（不加载 Checkpoint）")
        return None

    print(f"✓ 已选择版本: {selected_version.name}\n")

    # 第三层：选择 checkpoint 目录
    checkpoint_dirs = get_dirs_with_mtime(selected_version)

    if not checkpoint_dirs:
        # 如果没有子目录，说明 version 目录本身就是最终的 checkpoint
        print(f"✓ 已选择: {selected_version}")
        return str(selected_version)

    print(f"✓ 找到 {len(checkpoint_dirs)} 个 checkpoint 目录\n")

    selected_checkpoint = interactive_select_with_time(
        checkpoint_dirs,
        title=f"选择 Checkpoint ({selected_version.name})",
        show_name_only=True
    )

    if not selected_checkpoint:
        print("✓ 将使用基座模型（不加载 Checkpoint）")
        return None

    print(f"✓ 已选择: {selected_checkpoint}")
    return str(selected_checkpoint)


def select_model() -> Optional[str]:
    """
    交互式选择模型

    Returns:
        选中的模型名称，或 None
    """
    print("\n🔧 选择基座模型...")

    descriptions = [
        "2B 参数，轻量级",
        "4B 参数，平衡性能与速度",
        "8B 参数，较强能力",
        "32B 参数，最强能力（需要大显存）",
        "LLaVA-1.5 7B 参数，经典 VLM",
    ]

    selected = interactive_select_simple(
        AVAILABLE_MODELS,
        title="选择基座模型",
        descriptions=descriptions
    )

    if selected:
        print(f"✓ 已选择模型: {selected}")
    else:
        print("❌ 已取消选择")

    return selected


def select_test_set(base_dir: str = "dataset/NAIVE") -> Optional[str]:
    """
    交互式选择测试集

    Args:
        base_dir: 测试集目录

    Returns:
        选中的测试集路径字符串，或 None
    """
    base_path = Path(base_dir)

    if not base_path.exists():
        print(f"❌ 目录不存在: {base_dir}")
        return None

    print(f"\n🔍 扫描 {base_dir} 目录...")
    files = get_files_with_mtime(base_path, suffix=".jsonl")

    if not files:
        print(f"❌ 在 {base_dir} 目录下没有找到任何 .jsonl 文件")
        return None

    print(f"✓ 找到 {len(files)} 个测试集文件\n")

    selected = interactive_select_with_time(
        files,
        title="选择测试集",
        show_name_only=True,
        show_size=True
    )

    if selected:
        print(f"✓ 已选择测试集: {selected}")
        return str(selected)
    else:
        print("❌ 已取消选择")
        return None


# 预定义的 batch size 列表
AVAILABLE_BATCH_SIZES = [1, 2, 4, 8, 16, 32, 64, 128]


def select_batch_size() -> int:
    """
    交互式选择 batch size

    Returns:
        选中的 batch size，默认返回 1
    """
    print("\n🔧 选择 Batch Size...")

    items = [str(bs) for bs in AVAILABLE_BATCH_SIZES]
    descriptions = [
        "单样本推理，最稳定",
        "小批量",
        "小批量",
        "中等批量",
        "中等批量",
        "大批量，需要较大显存",
        "大批量，需要较大显存",
        "超大批量，需要大显存",
    ]

    selected = interactive_select_simple(
        items,
        title="选择 Batch Size",
        descriptions=descriptions
    )

    if selected:
        batch_size = int(selected)
        print(f"✓ 已选择 Batch Size: {batch_size}")
        return batch_size
    else:
        print("✓ 使用默认 Batch Size: 1")
        return 1


if __name__ == "__main__":
    # 测试
    print("=== 测试模型选择 ===")
    model = select_model()
    print(f"模型: {model}\n")

    print("=== 测试测试集选择 ===")
    test_set = select_test_set()
    print(f"测试集: {test_set}\n")

    print("=== 测试 Checkpoint 选择 ===")
    ckpt = select_checkpoint()
    print(f"Checkpoint: {ckpt}")
