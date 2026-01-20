"""
CMMEvents 到 Unified Event Schema 的映射表

事件类型和论元角色的中英文对照，
基于 events.json 中的 unified_event_schema 定义。
"""

# 事件类型映射: 中文 event_type → (event_class, event_subtype)
# 基于 CMMEvents 的 34 种事件类型
EVENT_TYPE_MAP = {
    # Travel (旅游类)
    "旅游类-参观类": ("Travel", "Visit"),
    "旅游类-拍照类": ("Travel", "Photography"),

    # Activity (活动类)
    "活动类-会议类": ("Activity", "Meeting"),
    "活动类-表演类": ("Activity", "Performance"),
    "活动类-比赛类": ("Activity", "Competition"),
    "活动类-阅兵类": ("Activity", "Parade"),
    "活动类-颁奖类": ("Activity", "Awarded"),
    "活动类-庆祝类": ("Activity", "Celebration"),
    "活动类-悼念类": ("Activity", "Memorial"),

    # Natural Disaster (自然灾害类)
    "自然灾害类-自然灾害类": ("Natural Disaster", "Natural Disaster"),

    # Rescue (救援类)
    "救援类-救助类": ("Rescue", "Rescue"),
    "救援类-灭火类": ("Rescue", "Extinguishing"),

    # Agriculture (农业类)
    "农业类-采摘类": ("Agriculture", "Picking"),
    "农业类-种植类": ("Agriculture", "Planting"),

    # Communication (交流类)
    "交流类-谈话类": ("Communication", "Conversation"),
    "交流类-读类": ("Communication", "Reading"),
    "交流类-介绍类": ("Communication", "Introduction"),

    # Gathering (聚集类)
    "聚集类-聚集类": ("Gathering", "Gathering"),
    "聚集类-排队类": ("Gathering", "Queuing"),
    "聚集类-等待类": ("Gathering", "Waiting"),

    # Writing (写类)
    "写类-签署类": ("Writing", "Writing"),
    "写类-绘画类": ("Writing", "Painting"),

    # Public Security (治安类)
    "治安类-警戒类": ("Public Security", "Vigilance"),
    "治安类-抗议类": ("Public Security", "Protest"),

    # Lifestyle (生活类)
    "生活类-吃类": ("Lifestyle", "Eating"),
    "生活类-买卖类": ("Lifestyle", "Trading"),
    "生活类-玩类": ("Lifestyle", "Playing"),
    "生活类-休闲类": ("Lifestyle", "Leisure"),

    # Mobile (移动类)
    "移动类-走类": ("Mobile", "Walking"),
    "移动类-驾驶类": ("Mobile", "Driving"),
    "移动类-运输类": ("Mobile", "Transport"),

    # Work (工作类)
    "工作类-劳作类": ("Work", "Labour"),

    # Exhibition (展出类)
    "展出类-展示类": ("Exhibition", "Presenting"),
    "展出类-绽开类": ("Exhibition", "Bloom"),
}


# 论元角色映射: 中文角色 → 英文角色
# 基于 CMMEvents 的 118 种论元角色
ROLE_MAP = {
    # 通用角色
    "时间": "Time",
    "主体": "Subject",
    "参与者": "Participants",

    # Travel (旅游类)
    "参观者": "Subject",
    "参观地点": "Place",
    "参观内容": "Object",
    "拍照者": "Person",
    "拍照对象": "Subject",
    "拍照地点": "Place",
    "拍照工具": "Instrument",

    # Activity (活动类)
    "组织者": "Organizer",
    "会议地点": "Place",
    "表演者": "Performer",
    "表演内容": "Content of performance",
    "表演地点": "Place",
    "参赛者": "Contestant",
    "比赛项目": "Competition Event",
    "比赛地点": "Place",
    "检阅者": "Reviewer",
    "参与部队": "Participating Forces",
    "阅兵内容": "Parade Content",
    "阅兵地点": "Place",
    "获奖者": "Winner",
    "获奖项目": "Awarded Programme",
    "颁奖地点": "Place",
    "庆祝者": "Celebrant",
    "庆祝内容": "Content of celebration",
    "庆祝地点": "Place",
    "悼念内容": "Content of Memorial",
    "悼念方式": "Manner of Memorial",
    "悼念地点": "Place",

    # Natural Disaster (自然灾害类)
    "自然灾害": "Type of Natural Disaster",
    "自然灾害地点": "Place",
    "受影响者": "Affected Person",

    # Rescue (救援类)
    "救助者": "Rescuer",
    "受助者": "Recipient",
    "救助地点": "Place",
    "受助地点": "Place",
    "灭火人员": "Extinguishers",
    "灭火工具": "Extinguishing Instrument",
    "灭火对象": "Objects of Fire",
    "火灾地点": "Place",

    # Agriculture (农业类)
    "采摘者": "Pickers",
    "采摘植物": "Picked Plants",
    "采摘地点": "Place",
    "种植者": "Grower",
    "种植植物": "Cultivated Plant",
    "种植地点": "Place",

    # Communication (交流类)
    "谈话内容": "Content of Conversation",
    "谈话地点": "Place",
    "读者": "Reader",
    "阅读材料": "Reading Material",
    "阅读地点": "Place",
    "介绍者": "Introducer",
    "介绍对象": "Subject of introduction",
    "介绍内容": "Content of introduction",
    "介绍内容 ": "Content of introduction",  # 注意：原数据中有带空格的版本
    "介绍地点": "Place",

    # Gathering (聚集类)
    "聚集目的": "Purpose of Gathering",
    "聚集地点": "Place",
    "排队者": "Queuers",
    "排队目的": "Purpose of Queuing",
    "排队地点": "Place",
    "等待者": "Waiter",
    "等待目的": "Purpose of Waiting",
    "等待地点": "Place",

    # Writing (写类)
    "写作者": "Writer",
    "写者": "Writer",
    "写作内容": "Content of Writing",
    "写作对象": "Object of Writing",
    "写作工具": "Writing Instrument",
    "写作地点": "Place",
    "绘画者": "Painter",
    "绘画内容": "Content of Painting",
    "绘画对象": "Object of Painting",
    "绘画工具": "Painting Tool",
    "绘画地点": "Place",

    # Public Security (治安类)
    "警戒单位": "Vigilance Unit",
    "警戒措施": "Vigilance Measures",
    "警戒地点": "Place",
    "抗议行为": "Confrontational behaviour",
    "对抗行为": "Confrontational behaviour",
    "抗议内容": "Content of protest",
    "抗议地点": "Place",

    # Lifestyle (生活类)
    "用餐者": "Diner",
    "食物": "Food",
    "吃地点": "Place",
    "用餐地点": "Place",
    "购买者/售卖者": "Purchaser/Seller",
    "购买者/售卖者2": "Purchaser/Seller",
    "物品": "Item",
    "物品1": "Item",
    "物品2": "Item",
    "买卖地点": "Place",
    "玩家": "Player",
    "游戏": "Game",
    "玩地点": "Place",
    "休闲地点": "Place",

    # Mobile (移动类)
    "行走者": "Walker",
    "出发地": "Origin",
    "出发地1": "Origin",
    "出发点": "Origin",
    "目的地": "Destination",
    "驾驶者": "Driver",
    "交通工具": "Vehicle",
    "交通工具2": "Vehicle",
    "驾驶目的": "Purpose of Driving",
    "运输者": "Transporters",
    "运输工具": "Instrument",
    "运输对象": "Goods",

    # Work (工作类)
    "劳动者": "Labourer",
    "劳作对象": "Object of Labour",
    "劳作地点": "Place",

    # Exhibition (展出类)
    "展示者": "Displayer",
    "展示对象": "Object of Display",
    "展示地点": "Place",
    "绽开地点": "Place",

    # 其他/特殊
    "新年": "Time",  # 特殊时间标记
}


# 图像注解中的语义角色映射 (annotation_image.json)
# 英文角色名 → 统一的论元角色
IMAGE_ROLE_MAP = {
    "agent": "Subject",
    "food": "Food",
    "place": "Place",
    "goods": "Item",
    "item": "Item",
    "event": "Competition Event",
    "tool": "Instrument",
}


def get_event_type(chinese_type: str) -> tuple:
    """
    获取事件类型的英文映射

    Args:
        chinese_type: 中文事件类型，如 "活动类-颁奖类"

    Returns:
        (event_class, event_subtype) 元组，如 ("Activity", "Awarded")
        如果未找到映射，返回原始中文类型拆分
    """
    if chinese_type in EVENT_TYPE_MAP:
        return EVENT_TYPE_MAP[chinese_type]

    # Fallback: 尝试按 "-" 拆分
    if "-" in chinese_type:
        parts = chinese_type.split("-", 1)
        return (parts[0], parts[1])

    return (chinese_type, chinese_type)


def get_role(chinese_role: str) -> str:
    """
    获取论元角色的英文映射

    Args:
        chinese_role: 中文角色名，如 "参观者"

    Returns:
        英文角色名，如 "Subject"
        如果未找到映射，返回原始中文
    """
    return ROLE_MAP.get(chinese_role, chinese_role)
