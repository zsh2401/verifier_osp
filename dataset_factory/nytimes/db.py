"""
NYTimes 数据库 ORM 模型定义

用法:
    from src.dataset_factory.nytimes.db import (
        get_session,
        RawArticle,
        MMArticle,
        MMLLabel,
        FeedbackSample,
        create_feedback_sample_table_class
    )
"""

from sqlalchemy import create_engine, Column, String, Float, Text, Integer, ForeignKey
from sqlalchemy.orm import declarative_base, sessionmaker, Session, relationship

Base = declarative_base()


class RawArticle(Base):
    """NYTimes 原始文章表"""
    __tablename__ = 'raw'

    # 主键使用 _id
    _id = Column(String, primary_key=True)

    # 文本字段
    abstract = Column(Text)
    web_url = Column(String)
    snippet = Column(Text)
    lead_paragraph = Column(Text)
    print_section = Column(String)
    print_page = Column(Float)  # CSV 中是浮点数如 2.0
    source = Column(String)
    pub_date = Column(String)
    document_type = Column(String)
    news_desk = Column(String)
    section_name = Column(String)
    type_of_material = Column(String)
    word_count = Column(Float)
    uri = Column(String)
    subsection_name = Column(String)

    # 需要 ast.literal_eval 转 JSON 的字段
    multimedia = Column(Text)  # JSON string
    headline = Column(Text)    # JSON string
    keywords = Column(Text)    # JSON string
    byline = Column(Text)      # JSON string


class MMArticle(Base):
    """
    多模态文章索引表

    表名动态生成为 mm_[image_type]，如 mm_jumbo, mm_xlarge
    """
    __tablename__ = 'mm_article'  # 默认表名，实际使用时会动态指定

    id = Column(Integer, primary_key=True, autoincrement=True)
    article_id = Column(String, ForeignKey('raw._id'), nullable=False)
    image_path = Column(String, nullable=False)

    # 关联到 RawArticle
    article = relationship('RawArticle', backref='mm_articles', foreign_keys=[article_id])


class MMLLabel(Base):
    """
    多模态标注表

    表名动态生成为 mml_[suffix]，如 mml_labeled
    """
    __tablename__ = 'mml_label'  # 默认表名，实际使用时会动态指定

    id = Column(Integer, primary_key=True, autoincrement=True)
    article_id = Column(String, ForeignKey('raw._id'), nullable=False)
    image_path = Column(String, nullable=True)  # 图片路径
    label = Column(Text, nullable=True)  # JSON string，标注结果
    model = Column(String, nullable=True)  # 使用的模型名称
    task_status = Column(String, nullable=False, default='pending')  # pending, labeling, labeled, failed

    # 关联到 RawArticle
    article = relationship('RawArticle', backref='mml_labels', foreign_keys=[article_id])


class FeedbackSample(Base):
    """
    验证器训练样本表

    存储从标注数据生成的正负样本，用于验证器训练。
    每个样本包含：
    - 输入：经过规范化/扰动的事件列表
    - 输出：VerifierFeedbackV2 格式的反馈

    表名可动态指定，默认为 'feedback_samples'
    """
    __tablename__ = 'feedback_samples'  # 默认表名，可通过参数动态指定

    id = Column(Integer, primary_key=True, autoincrement=True)
    article_id = Column(String, nullable=False)  # 关联到 raw._id
    truth_table = Column(String, nullable=False)  # 来源表名（如 mml_jumbo_even_picked_washed_labeled）
    truth_id = Column(Integer, nullable=False)  # 连接到 truth_table 的标注 ID
    input = Column(Text, nullable=False)  # JSON string: normalized event list
    gold = Column(Text, nullable=False)   # JSON string: VerifierFeedbackV2 格式


def create_mm_table_class(table_name: str):
    """
    动态创建指定表名的 MMArticle 类

    Args:
        table_name: 表名，必须以 'mm_' 开头，如 'mm_jumbo'

    Returns:
        动态生成的 ORM 类
    """
    if not table_name.startswith('mm_'):
        raise ValueError(f"表名必须以 'mm_' 开头: {table_name}")

    class DynamicMMArticle(Base):
        __tablename__ = table_name
        __table_args__ = {'extend_existing': True}

        id = Column(Integer, primary_key=True, autoincrement=True)
        article_id = Column(String, ForeignKey('raw._id'), nullable=False)
        image_path = Column(String, nullable=False)

    return DynamicMMArticle


def create_mml_table_class(table_name: str):
    """
    动态创建指定表名的 MMLLabel 类

    Args:
        table_name: 表名，必须以 'mml_' 开头，如 'mml_labeled'

    Returns:
        动态生成的 ORM 类
    """
    if not table_name.startswith('mml_'):
        raise ValueError(f"表名必须以 'mml_' 开头: {table_name}")

    class DynamicMMLLabel(Base):
        __tablename__ = table_name
        __table_args__ = {'extend_existing': True}

        id = Column(Integer, primary_key=True, autoincrement=True)
        article_id = Column(String, ForeignKey('raw._id'), nullable=False)
        image_path = Column(String, nullable=True)
        label = Column(Text, nullable=True)
        model = Column(String, nullable=True)
        task_status = Column(String, nullable=False, default='pending')

    return DynamicMMLLabel


def create_feedback_sample_table_class(table_name: str):
    """
    动态创建指定表名的 FeedbackSample 类

    Args:
        table_name: 表名

    Returns:
        动态生成的 ORM 类

    Example:
        >>> FeedbackSampleClass = create_feedback_sample_table_class('feedback_samples_v1')
        >>> session.query(FeedbackSampleClass).filter_by(truth_table='mml_jumbo').all()
    """
    class DynamicFeedbackSample(Base):
        __tablename__ = table_name
        __table_args__ = {'extend_existing': True}

        id = Column(Integer, primary_key=True, autoincrement=True)
        article_id = Column(String, nullable=False)
        truth_table = Column(String, nullable=False)
        truth_id = Column(Integer, nullable=False)
        input = Column(Text, nullable=False)
        gold = Column(Text, nullable=False)

    return DynamicFeedbackSample


def get_engine(db_path: str):
    """创建数据库引擎"""
    return create_engine(f'sqlite:///{db_path}', echo=False)


def get_session(db_path: str) -> Session:
    """获取数据库会话"""
    engine = get_engine(db_path)
    SessionLocal = sessionmaker(bind=engine)
    return SessionLocal()


def init_db(db_path: str):
    """初始化数据库（创建所有表）"""
    engine = get_engine(db_path)
    Base.metadata.create_all(engine)
    return engine
