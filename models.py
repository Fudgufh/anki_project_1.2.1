# models.py - 数据库模型
import sqlite3
import json
from datetime import datetime
from typing import List, Dict, Optional
import os

DB_PATH = 'data/english_learning.db'


def init_db():
    """初始化数据库"""
    os.makedirs('data', exist_ok=True)

    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    # 用户表
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            password TEXT NOT NULL,
            email TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            last_login TIMESTAMP,
            settings TEXT DEFAULT '{}'
        )
    ''')

    # 词汇记录表
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS vocabulary_records (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            word TEXT NOT NULL,
            word_type TEXT,
            context TEXT,
            mastery_level INTEGER DEFAULT 0,
            review_count INTEGER DEFAULT 0,
            last_reviewed TIMESTAMP,
            first_seen TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            notes TEXT,
            FOREIGN KEY (user_id) REFERENCES users (id)
        )
    ''')

    # 随机词汇历史表
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS random_word_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            word TEXT NOT NULL,
            shown_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            is_known BOOLEAN DEFAULT 0,
            response_time INTEGER,
            FOREIGN KEY (user_id) REFERENCES users (id)
        )
    ''')

    # 句子分析历史表
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS sentence_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            original_sentence TEXT NOT NULL,
            analysis_result TEXT,
            analyzed_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (user_id) REFERENCES users (id)
        )
    ''')

    # 创建默认用户（用于测试）
    cursor.execute('''
        INSERT OR IGNORE INTO users (username, password, email)
        VALUES ('guest', 'guest', 'guest@example.com')
    ''')

    cursor.execute('''
        INSERT OR IGNORE INTO users (username, password, email)
        VALUES ('demo', 'demo', 'demo@example.com')
    ''')

    conn.commit()
    conn.close()
    print("✓ 数据库初始化完成")


def get_db_connection():
    """获取数据库连接"""
    return sqlite3.connect(DB_PATH)


class UserManager:
    """用户管理器"""

    @staticmethod
    def create_user(username: str, password: str, email: str = None) -> Optional[int]:
        """创建新用户"""
        try:
            conn = get_db_connection()
            cursor = conn.cursor()
            cursor.execute(
                'INSERT INTO users (username, password, email) VALUES (?, ?, ?)',
                (username, password, email)
            )
            user_id = cursor.lastrowid
            conn.commit()
            conn.close()
            return user_id
        except sqlite3.IntegrityError:
            return None

    @staticmethod
    def verify_user(username: str, password: str) -> Optional[Dict]:
        """验证用户"""
        conn = get_db_connection()
        cursor = conn.cursor()
        cursor.execute(
            'SELECT id, username, email, settings FROM users WHERE username = ? AND password = ?',
            (username, password)
        )
        row = cursor.fetchone()
        conn.close()

        if row:
            # 更新最后登录时间
            UserManager.update_last_login(row[0])
            return {
                'id': row[0],
                'username': row[1],
                'email': row[2],
                'settings': json.loads(row[3]) if row[3] else {}
            }
        return None

    @staticmethod
    def update_last_login(user_id: int):
        """更新最后登录时间"""
        conn = get_db_connection()
        cursor = conn.cursor()
        cursor.execute(
            'UPDATE users SET last_login = CURRENT_TIMESTAMP WHERE id = ?',
            (user_id,)
        )
        conn.commit()
        conn.close()

    @staticmethod
    def update_settings(user_id: int, settings: Dict):
        """更新用户设置"""
        conn = get_db_connection()
        cursor = conn.cursor()
        cursor.execute(
            'UPDATE users SET settings = ? WHERE id = ?',
            (json.dumps(settings), user_id)
        )
        conn.commit()
        conn.close()

    @staticmethod
    def get_user(user_id: int) -> Optional[Dict]:
        """获取用户信息"""
        conn = get_db_connection()
        cursor = conn.cursor()
        cursor.execute('SELECT id, username, email, settings FROM users WHERE id = ?', (user_id,))
        row = cursor.fetchone()
        conn.close()

        if row:
            return {
                'id': row[0],
                'username': row[1],
                'email': row[2],
                'settings': json.loads(row[3]) if row[3] else {}
            }
        return None


class VocabularyManager:
    """词汇管理器"""

    @staticmethod
    def add_record(user_id: int, word: str, word_type: str = None,
                   context: str = None, notes: str = None) -> int:
        """添加词汇记录"""
        conn = get_db_connection()
        cursor = conn.cursor()

        # 检查是否已存在
        cursor.execute(
            'SELECT id, mastery_level, review_count FROM vocabulary_records WHERE user_id = ? AND word = ?',
            (user_id, word)
        )
        existing = cursor.fetchone()

        if existing:
            # 更新
            cursor.execute(
                '''UPDATE vocabulary_records 
                   SET last_reviewed = CURRENT_TIMESTAMP,
                       review_count = review_count + 1
                   WHERE id = ?''',
                (existing[0],)
            )
            record_id = existing[0]
        else:
            # 新增
            cursor.execute(
                '''INSERT INTO vocabulary_records 
                   (user_id, word, word_type, context, notes, first_seen, last_reviewed)
                   VALUES (?, ?, ?, ?, ?, CURRENT_TIMESTAMP, CURRENT_TIMESTAMP)''',
                (user_id, word, word_type, context, notes)
            )
            record_id = cursor.lastrowid

        conn.commit()
        conn.close()
        return record_id

    @staticmethod
    def update_mastery(user_id: int, word: str, mastery_delta: int = 1):
        """更新掌握程度"""
        conn = get_db_connection()
        cursor = conn.cursor()
        cursor.execute(
            '''UPDATE vocabulary_records 
               SET mastery_level = MIN(5, mastery_level + ?),
                   last_reviewed = CURRENT_TIMESTAMP
               WHERE user_id = ? AND word = ?''',
            (mastery_delta, user_id, word)
        )
        conn.commit()
        conn.close()

    @staticmethod
    def get_records(user_id: int, limit: int = 50,
                    sort_by: str = 'last_reviewed') -> List[Dict]:
        """获取用户词汇记录"""
        conn = get_db_connection()
        cursor = conn.cursor()

        order_map = {
            'last_reviewed': 'last_reviewed DESC',
            'first_seen': 'first_seen DESC',
            'mastery': 'mastery_level ASC',
            'review_count': 'review_count DESC',
            'word': 'word ASC'
        }

        order = order_map.get(sort_by, 'last_reviewed DESC')

        cursor.execute(
            f'''SELECT id, word, word_type, mastery_level, review_count, 
                       first_seen, last_reviewed, notes
               FROM vocabulary_records 
               WHERE user_id = ? 
               ORDER BY {order}
               LIMIT ?''',
            (user_id, limit)
        )

        rows = cursor.fetchall()
        conn.close()

        return [
            {
                'id': row[0],
                'word': row[1],
                'word_type': row[2],
                'mastery_level': row[3],
                'review_count': row[4],
                'first_seen': row[5],
                'last_reviewed': row[6],
                'notes': row[7]
            }
            for row in rows
        ]

    @staticmethod
    def get_statistics(user_id: int) -> Dict:
        """获取词汇学习统计"""
        conn = get_db_connection()
        cursor = conn.cursor()

        cursor.execute(
            '''SELECT COUNT(*) as total,
                      SUM(CASE WHEN mastery_level >= 3 THEN 1 ELSE 0 END) as learned,
                      SUM(CASE WHEN mastery_level >= 4 THEN 1 ELSE 0 END) as mastered,
                      AVG(mastery_level) as avg_mastery,
                      AVG(review_count) as avg_reviews
               FROM vocabulary_records 
               WHERE user_id = ?''',
            (user_id,)
        )
        row = cursor.fetchone()
        conn.close()

        return {
            'total': row[0] or 0,
            'learned': row[1] or 0,
            'mastered': row[2] or 0,
            'avg_mastery': round(row[3] or 0, 2),
            'avg_reviews': round(row[4] or 0, 2)
        }


class RandomWordManager:
    """随机词汇管理器"""

    # 预设词汇库（基于WordNet的常用词汇）
    DEFAULT_WORDS = [
        {'word': 'teacher', 'type': 'noun', 'chinese': '教师', 'difficulty': 1},
        {'word': 'student', 'type': 'noun', 'chinese': '学生', 'difficulty': 1},
        {'word': 'learn', 'type': 'verb', 'chinese': '学习', 'difficulty': 1},
        {'word': 'teach', 'type': 'verb', 'chinese': '教学', 'difficulty': 1},
        {'word': 'knowledge', 'type': 'noun', 'chinese': '知识', 'difficulty': 2},
        {'word': 'education', 'type': 'noun', 'chinese': '教育', 'difficulty': 2},
        {'word': 'skill', 'type': 'noun', 'chinese': '技能', 'difficulty': 2},
        {'word': 'understand', 'type': 'verb', 'chinese': '理解', 'difficulty': 2},
        {'word': 'practice', 'type': 'verb', 'chinese': '练习', 'difficulty': 2},
        {'word': 'improve', 'type': 'verb', 'chinese': '提高', 'difficulty': 2},
        {'word': 'achieve', 'type': 'verb', 'chinese': '实现', 'difficulty': 3},
        {'word': 'comprehend', 'type': 'verb', 'chinese': '领会', 'difficulty': 3},
        {'word': 'accomplish', 'type': 'verb', 'chinese': '完成', 'difficulty': 3},
        {'word': 'diligent', 'type': 'adj', 'chinese': '勤奋的', 'difficulty': 2},
        {'word': 'intelligent', 'type': 'adj', 'chinese': '聪明的', 'difficulty': 2},
        {'word': 'innovative', 'type': 'adj', 'chinese': '创新的', 'difficulty': 3},
        {'word': 'persistent', 'type': 'adj', 'chinese': '坚持不懈的', 'difficulty': 3},
        {'word': 'effectively', 'type': 'adv', 'chinese': '有效地', 'difficulty': 3},
        {'word': 'thoroughly', 'type': 'adv', 'chinese': '彻底地', 'difficulty': 3},
    ]

    @staticmethod
    def get_random_word(difficulty: int = None) -> Dict:
        """获取随机词汇"""
        import random

        words = RandomWordManager.DEFAULT_WORDS
        if difficulty is not None:
            words = [w for w in words if w['difficulty'] == difficulty]
            if not words:
                words = RandomWordManager.DEFAULT_WORDS

        return random.choice(words)

    @staticmethod
    def get_word_by_level(user_id: int, data_manager=None) -> Dict:
        """根据用户掌握情况获取推荐词汇"""
        # 获取用户已有词汇
        records = VocabularyManager.get_records(user_id, limit=100)
        known_words = {r['word'] for r in records}

        # 筛选未学过的词汇
        available_words = [w for w in RandomWordManager.DEFAULT_WORDS
                           if w['word'] not in known_words]

        if not available_words:
            available_words = RandomWordManager.DEFAULT_WORDS

        import random
        return random.choice(available_words)

    @staticmethod
    def record_history(user_id: int, word: str, is_known: bool = False,
                       response_time: int = None):
        """记录随机词汇历史"""
        conn = get_db_connection()
        cursor = conn.cursor()
        cursor.execute(
            '''INSERT INTO random_word_history (user_id, word, is_known, response_time)
               VALUES (?, ?, ?, ?)''',
            (user_id, word, 1 if is_known else 0, response_time)
        )
        conn.commit()
        conn.close()

    @staticmethod
    def get_history(user_id: int, limit: int = 20) -> List[Dict]:
        """获取随机词汇历史"""
        conn = get_db_connection()
        cursor = conn.cursor()
        cursor.execute(
            '''SELECT word, shown_at, is_known, response_time
               FROM random_word_history 
               WHERE user_id = ? 
               ORDER BY shown_at DESC 
               LIMIT ?''',
            (user_id, limit)
        )
        rows = cursor.fetchall()
        conn.close()

        return [
            {
                'word': row[0],
                'shown_at': row[1],
                'is_known': bool(row[2]),
                'response_time': row[3]
            }
            for row in rows
        ]