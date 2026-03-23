# crawler.py - 数据爬取模块（作为公开数据集的补充）
import urllib.request
import urllib.parse
import json
import re
import time
import os
from bs4 import BeautifulSoup
from datetime import datetime


class VocabularyCrawler:
    """词汇数据爬虫 - 从多个来源获取数据"""

    def __init__(self):
        self.cache_dir = 'data/crawler_cache'
        os.makedirs(self.cache_dir, exist_ok=True)
        self.session_cache = {}

        # 请求头
        self.headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36',
            'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8',
            'Accept-Language': 'en-US,en;q=0.5',
        }

    def _get_cache(self, key):
        """获取缓存"""
        if key in self.session_cache:
            return self.session_cache[key]

        cache_file = os.path.join(self.cache_dir, f'{key}.json')
        if os.path.exists(cache_file):
            try:
                with open(cache_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    self.session_cache[key] = data
                    return data
            except:
                return None
        return None

    def _set_cache(self, key, data):
        """设置缓存"""
        self.session_cache[key] = data
        cache_file = os.path.join(self.cache_dir, f'{key}.json')
        with open(cache_file, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False)

    def crawl_thesaurus(self, word):
        """从Thesaurus.com获取同义词"""
        cache_key = f'thesaurus_{word}'
        cached = self._get_cache(cache_key)
        if cached:
            return cached

        try:
            url = f"https://www.thesaurus.com/browse/{urllib.parse.quote(word)}"
            req = urllib.request.Request(url, headers=self.headers)

            with urllib.request.urlopen(req, timeout=10) as response:
                html = response.read().decode('utf-8')

            soup = BeautifulSoup(html, 'html.parser')

            # 提取同义词（多种选择器尝试）
            synonyms = []

            # 尝试新版的CSS选择器
            selectors = [
                'a.css-1kg1yv8',
                'a[data-testid="synonym-link"]',
                'ul.css-17d6qyx li a',
                'div[data-testid="synonyms-list"] a'
            ]

            for selector in selectors:
                elements = soup.select(selector)
                for elem in elements[:15]:  # 取前15个
                    text = elem.get_text().strip()
                    if text and text.lower() != word.lower():
                        synonyms.append(text)
                if synonyms:
                    break

            # 提取反义词
            antonyms = []
            ant_selectors = [
                'section[data-testid="antonyms-section"] a',
                'div[data-testid="antonyms-list"] a'
            ]
            for selector in ant_selectors:
                elements = soup.select(selector)
                for elem in elements[:5]:
                    text = elem.get_text().strip()
                    if text:
                        antonyms.append(text)
                if antonyms:
                    break

            result = {
                'word': word,
                'synonyms': list(dict.fromkeys(synonyms))[:10],  # 去重
                'antonyms': list(dict.fromkeys(antonyms))[:5],
                'source': 'thesaurus.com',
                'crawled_at': datetime.now().isoformat()
            }

            self._set_cache(cache_key, result)
            time.sleep(0.5)  # 礼貌延迟
            return result

        except Exception as e:
            print(f"Thesaurus.com爬取失败 {word}: {e}")
            return None

    def crawl_dictionary(self, word):
        """从Dictionary.com获取定义"""
        cache_key = f'dictionary_{word}'
        cached = self._get_cache(cache_key)
        if cached:
            return cached

        try:
            url = f"https://www.dictionary.com/browse/{urllib.parse.quote(word)}"
            req = urllib.request.Request(url, headers=self.headers)

            with urllib.request.urlopen(req, timeout=10) as response:
                html = response.read().decode('utf-8')

            soup = BeautifulSoup(html, 'html.parser')

            # 提取定义
            definitions = []
            def_selectors = [
                'div[data-testid="word-def"]',
                'section[data-testid="word-def-section"]',
                'div.e1q3nk1v3',
                'span.one-click-content'
            ]

            for selector in def_selectors:
                elements = soup.select(selector)
                for elem in elements[:3]:
                    text = elem.get_text().strip()
                    if text and len(text) > 10:
                        definitions.append(text)
                if definitions:
                    break

            # 提取词性
            pos = 'unknown'
            pos_selectors = ['span.luna-pos', 'span.e1q3nk1v4']
            for selector in pos_selectors:
                elem = soup.select_one(selector)
                if elem:
                    pos = elem.get_text().strip()
                    break

            result = {
                'word': word,
                'definitions': definitions[:3],
                'pos': pos,
                'source': 'dictionary.com',
                'crawled_at': datetime.now().isoformat()
            }

            self._set_cache(cache_key, result)
            time.sleep(0.5)
            return result

        except Exception as e:
            print(f"Dictionary.com爬取失败 {word}: {e}")
            return None

    def crawl_vocabulary_com(self, word):
        """从Vocabulary.com获取例句和详细解释"""
        cache_key = f'vocabulary_{word}'
        cached = self._get_cache(cache_key)
        if cached:
            return cached

        try:
            url = f"https://www.vocabulary.com/dictionary/{urllib.parse.quote(word)}"
            req = urllib.request.Request(url, headers=self.headers)

            with urllib.request.urlopen(req, timeout=10) as response:
                html = response.read().decode('utf-8')

            soup = BeautifulSoup(html, 'html.parser')

            # 提取简短定义
            short_def = ''
            def_elem = soup.select_one('p.short')
            if def_elem:
                short_def = def_elem.get_text().strip()

            # 提取长定义
            long_def = ''
            long_elem = soup.select_one('p.long')
            if long_elem:
                long_def = long_elem.get_text().strip()

            # 提取例句
            examples = []
            example_elems = soup.select('div.example') or soup.select('div.sentence')
            for elem in example_elems[:5]:
                text = elem.get_text().strip()
                if text:
                    examples.append(text)

            result = {
                'word': word,
                'short_definition': short_def,
                'long_definition': long_def,
                'examples': examples,
                'source': 'vocabulary.com',
                'crawled_at': datetime.now().isoformat()
            }

            self._set_cache(cache_key, result)
            time.sleep(0.5)
            return result

        except Exception as e:
            print(f"Vocabulary.com爬取失败 {word}: {e}")
            return None

    def crawl_wordnik(self, word, api_key=None):
        """从Wordnik API获取数据（需要API key）"""
        if not api_key:
            return None

        cache_key = f'wordnik_{word}'
        cached = self._get_cache(cache_key)
        if cached:
            return cached

        try:
            base_url = "https://api.wordnik.com/v4/word.json"
            headers = {'api_key': api_key}

            # 获取定义
            def_url = f"{base_url}/{urllib.parse.quote(word)}/definitions"
            req = urllib.request.Request(f"{def_url}?api_key={api_key}")

            with urllib.request.urlopen(req, timeout=10) as response:
                defs = json.loads(response.read().decode('utf-8'))

            # 获取例句
            ex_url = f"{base_url}/{urllib.parse.quote(word)}/examples"
            req = urllib.request.Request(f"{ex_url}?api_key={api_key}")

            with urllib.request.urlopen(req, timeout=10) as response:
                ex_data = json.loads(response.read().decode('utf-8'))

            result = {
                'word': word,
                'definitions': [d.get('text') for d in defs[:3] if d.get('text')],
                'examples': [e.get('text') for e in ex_data.get('examples', [])[:5] if e.get('text')],
                'source': 'wordnik.com',
                'crawled_at': datetime.now().isoformat()
            }

            self._set_cache(cache_key, result)
            return result

        except Exception as e:
            print(f"Wordnik API失败 {word}: {e}")
            return None

    def enrich_word_data(self, word, use_crawler=False):
        """整合多个来源的数据"""
        if not use_crawler:
            return None

        print(f"正在爬取 {word} 的数据...")

        # 尝试多个来源
        thesaurus_data = self.crawl_thesaurus(word)
        dict_data = self.crawl_dictionary(word)
        vocab_data = self.crawl_vocabulary_com(word)

        # 合并数据
        enriched = {
            'word': word,
            'synonyms': [],
            'definitions': [],
            'examples': [],
            'sources': []
        }

        if thesaurus_data:
            enriched['synonyms'] = thesaurus_data.get('synonyms', [])
            enriched['antonyms'] = thesaurus_data.get('antonyms', [])
            enriched['sources'].append('thesaurus.com')

        if dict_data:
            enriched['definitions'] = dict_data.get('definitions', [])
            enriched['pos'] = dict_data.get('pos', 'unknown')
            enriched['sources'].append('dictionary.com')

        if vocab_data:
            if not enriched['definitions']:
                enriched['definitions'] = [vocab_data.get('short_definition')]
            enriched['examples'] = vocab_data.get('examples', [])
            enriched['sources'].append('vocabulary.com')

        enriched['enriched_at'] = datetime.now().isoformat()

        return enriched if enriched['sources'] else None


# 使用示例
if __name__ == '__main__':
    crawler = VocabularyCrawler()

    # 测试爬取
    test_words = ['teacher', 'learning', 'complex']

    for word in test_words:
        print(f"\n{'=' * 50}")
        print(f"查询单词: {word}")

        # 获取Thesaurus数据
        result = crawler.crawl_thesaurus(word)
        if result:
            print(f"同义词: {', '.join(result['synonyms'][:5])}")

        # 获取Dictionary数据
        result = crawler.crawl_dictionary(word)
        if result:
            print(f"定义: {result['definitions'][0] if result['definitions'] else 'N/A'}")

        time.sleep(1)  # 避免请求过快