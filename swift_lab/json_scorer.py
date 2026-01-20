import json

def flatten_json(data, prefix=""):
    """
    将任意嵌套的 JSON 对象转化为一个 '路径-值' 的原子集合。
    
    Args:
        data: 字典、列表或基本类型
        prefix: 当前递归的路径前缀
        
    Returns:
        set: 包含 (path, value) 元组的集合
    """
    out = set()

    # 情况 1: 字典 (Dict)
    # 递归处理每个 Key，将 Key 加入路径
    if isinstance(data, dict):
        for key, value in data.items():
            new_prefix = f"{prefix}.{key}" if prefix else key
            out.update(flatten_json(value, new_prefix))
            
    # 情况 2: 列表 (List)
    # 核心逻辑：不将 index 加入路径，从而忽略列表顺序。
    # 这意味着 list 被视为一个 bag (多重集)
    elif isinstance(data, list):
        for item in data:
            # 列表内的元素路径保持不变（继承父级），这样 ["A", "B"] 和 ["B", "A"] 
            # 生成的集合都是 {("root", "A"), ("root", "B")}
            out.update(flatten_json(item, prefix))
            
    # 情况 3: 基本类型 (String, Int, Float, Bool, None)
    # 这是递归的终点，形成一个原子事实
    else:
        # 将所有值转为字符串并去除首尾空格，忽略大小写差异（可选）
        val_str = str(data).strip()
        out.add((prefix, val_str))

    return out

def calculate_json_f1(pred_json_str:str, gt_json_str:str):
    """
    计算两个 JSON 字符串的 F1 相似度分数。
    
    Args:
        pred_json_str (str): 模型预测的 JSON 字符串
        gt_json_str (str): 标准答案的 JSON 字符串
        
    Returns:
        float: 0.0 到 1.0 之间的 F1 分数
    """
    # 1. 解析阶段：尝试将字符串转为 Python 对象
    try:
        pred_obj = json.loads(pred_json_str)
    except json.JSONDecodeError:
        # print("Warning: 预测结果不是合法的 JSON")
        return 0.0
    
    try:
        gt_obj = json.loads(gt_json_str)
    except json.JSONDecodeError:
        print("Error: 标准答案不是合法的 JSON，请检查数据集")
        return 0.0

    # 2. 扁平化阶段：转为集合
    pred_set = flatten_json(pred_obj)
    gt_set = flatten_json(gt_obj)

    # 3. 计算阶段：集合运算
    # 交集 (True Positives): 模型预测对的事实
    tp = len(pred_set.intersection(gt_set))
    
    # 预测集合大小 (TP + False Positives)
    pred_len = len(pred_set)
    
    # GT 集合大小 (TP + False Negatives)
    gt_len = len(gt_set)

    # 4. 指标计算
    # 防止除以零
    precision = tp / pred_len if pred_len > 0 else 0.0
    recall = tp / gt_len if gt_len > 0 else 0.0
    
    if precision + recall == 0:
        return 0.0
        
    f1 = 2 * (precision * recall) / (precision + recall)
    
    return f1

# ==========================================
# 使用示例 (可以把这部分删掉直接调用上面的函数)
# ==========================================
if __name__ == "__main__":
    # 示例 1: 完美匹配（虽然顺序乱了）
    gt_1 = '{"event": "Attack", "args": ["Police", "Protester"]}'
    pred_1 = '{"args": ["Protester", "Police"], "event": "Attack"}'
    print(f"Test 1 (完美乱序): {calculate_json_f1(pred_1, gt_1)}")  
    # 输出: 1.0

    # 示例 2: 部分匹配（漏了一个，多了一个）
    gt_2 = '{"event": "Attack", "args": ["Police", "Protester"]}'
    pred_2 = '{"event": "Attack", "args": ["Police", "Journalist"]}'
    # GT集合: {(event, Attack), (args, Police), (args, Protester)} -> 3个
    # Pred集合: {(event, Attack), (args, Police), (args, Journalist)} -> 3个
    # 交集: {(event, Attack), (args, Police)} -> 2个
    # P = 2/3, R = 2/3, F1 = 0.666...
    print(f"Test 2 (部分匹配): {calculate_json_f1(pred_2, gt_2)}")
    # 输出: 0.6666666666666666

    # 示例 3: 结构嵌套错误
    gt_3 = '{"result": {"count": 5}}'
    pred_3 = '{"result": 5}' 
    # GT: {(result.count, 5)}
    # Pred: {(result, 5)}
    # 交集: 0
    print(f"Test 3 (结构错误): {calculate_json_f1(pred_3, gt_3)}")
    # 输出: 0.0
    
    # 示例 4: 非法 JSON
    print(f"Test 4 (非法输入): {calculate_json_f1('{bad json', gt_1)}")
    # 输出: 0.0