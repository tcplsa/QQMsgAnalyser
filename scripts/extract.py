import os
import sys
import re

_USER_SP = os.path.join(os.path.expanduser('~'), 'AppData', 'Roaming', 'Python',
                         f'Python{sys.version_info.major}{sys.version_info.minor}',
                         'site-packages')
if os.path.isdir(_USER_SP) and _USER_SP not in sys.path:
    sys.path.insert(0, _USER_SP)

import pandas as pd
import numpy as np

_PERIOD_RE = re.compile(r'@(\d{4}-\d{2}(?:-\d{2})?)$')

STYLE_PATTERNS = {
    # ── 话语标记 ──
    'discourse_yysy':         r'有一说一',
    'discourse_sshua':        r'说实话|老实说|讲真',
    'discourse_jdl':          r'讲道理|说真的',
    'discourse_bushiws':      r'不是我说|不是我说你',
    'discourse_wgj':          r'我感觉|我觉得|个人觉得',
    'discourse_syushi':       r'属于是',
    'discourse_bur':          r'bur',
    'discourse_bro':          r'bro',

    # ── 网络变体 ──
    'variant_qs':              r'\bqs\b',
    'variant_难崩':            r'难崩|难蚌',
    'variant_集美':            r'集美',
    'variant_尊嘟':            r'尊嘟|尊的',
    'variant_假嘟':            r'假嘟',
    'variant_绷不住':          r'绷不住|蚌埠住',
    'variant_典':              r'(?<!\w)典(?!\w)',
    'variant_孝':              r'(?<!\w)孝(?!\w)',
    'variant_乐':              r'(?<!\w)乐(?!\w)',
    'variant_吓哭了':          r'吓哭了',
    'variant_我去':            r'我去|wc|卧槽|我超',
    'variant_草':              r'草|艹|cao',

    # ── 句式模板 ──
    'pattern_nahXle':         r'那很[^，。！？]{1,10}了',
    'pattern_taihuai':        r'太坏了[,，\s][^，。！？]{1,20}',
    'pattern_shuyushi':       r'属于是[^，。！？]{1,15}了',
    'pattern_buhuizhen':      r'不会真[^，。！？]{1,10}吧',
    'pattern_zheXma':         r'这[^，。！？]{1,8}[吗嘛么]',
    'pattern_azhe':           r'啊这',

    # ── 语气词（句尾） ──
    'particle_惹':             r'惹[。！？\s]|惹$',
    'particle_嘛':             r'嘛[。！？\s]|嘛$',
    'particle_嗷':             r'嗷[。！？\s]|嗷$',
    'particle_捏':             r'捏[。！？\s]|捏$',
    'particle_的说':           r'的说[。！？\s]|的说$',
    'particle_罢':             r'罢[。！？\s]|罢$',
    'particle_呜':             r'呜{1,10}|呜$',
    'particle_qwq':             r'qwq[。！？\s]|qwq$',

    # ── 标点习惯 ──
    'punct_括号表情':          r'[（\(][^）\)]{1,10}[）\)]',
    'punct_波浪号':           r'~{2,}|～{2,}',
    'punct_连续感叹':         r'！{2,}',
    'punct_连续问号':         r'？{2,}',
    'punct_省略号':           r'。{3,}|\.{3,}|……',
    'punct_括号结尾':         r'[^。！？]?[（\(][^）\)]{0,5}[）\)][。！？]?[\s]',
}


def _count_style(text, patterns):
    import re
    counts = {}
    for name, pat in patterns.items():
        counts[name] = len(re.findall(pat, text))
    return counts

def load_stopwords(stopwords_path):
    return set(open(stopwords_path, 'r', encoding='utf-8').read().splitlines())

METHODS = {}

def register(name):
    def wapper(func):
        METHODS[name] = func
        return func
    return wapper

def tokenize(text, stopwords):
    import jieba
    words = jieba.lcut(text)
    filtered = []
    for word in words:
        word = word.strip()
        if not word or word in stopwords:
            continue
        if word.isdigit() or (len(word) == 1 and word.isalpha() and word.isascii()):
            continue
        filtered.append(word)
    return ' '.join(filtered)

def extract_user_key(user):
    m = _PERIOD_RE.search(user)
    return user[:m.start()] if m else user

def extract_period(user):
    m = _PERIOD_RE.search(user)
    return m.group(1) if m else ''

@register('tfidf')
def build_tfidf(user_docs, stopwords, max_features=5000, analyzer='word'):
    from sklearn.feature_extraction.text import TfidfVectorizer
    user_docs = user_docs.copy()
    if analyzer == "word":
        user_docs["tokens"] = user_docs["all_text"].apply(
            lambda text: tokenize(text, stopwords)
        )
        vectorizer = TfidfVectorizer(max_features=max_features)
        user_vectors = vectorizer.fit_transform(user_docs['tokens'])
    else:
        vectorizer = TfidfVectorizer(
            max_features=max_features,
            analyzer='char',
            ngram_range=(2, 5)
        )
        user_vectors = vectorizer.fit_transform(user_docs['all_text'])
    return vectorizer, user_vectors, user_docs

@register('style')
def build_style(user_docs, style_patterns = None, min_active = 3):
    if style_patterns is None:
        style_patterns = STYLE_PATTERNS
    user_docs = user_docs.copy()
    feat_list = user_docs["all_text"].apply(
        lambda text: _count_style(text, style_patterns)
    )
    feat_df = pd.DataFrame(feat_list.tolist())
    feat_df.index = user_docs.index
    user_vectors = feat_df.values.astype(np.float64)
    n_active_per_user = (user_vectors > 0).sum(axis=1)
    low_signal = n_active_per_user < min_active
    n_low = low_signal.sum()
    if n_low:
        user_vectors[low_signal] = 0
    return feat_df.columns.tolist(), user_vectors, user_docs

@register('timeslice')
def build_timeslice(user_docs, msg_path=None):
    data_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if msg_path is None:
        msg_path = os.path.join(data_dir, 'outputs', 'cleaned_messages.csv')

    df = pd.read_csv(msg_path)

    if 'time' not in df.columns:
        print("错误：cleaned_messages.csv 中没有 time 列，无法提取时段分布")
        return None, None, user_docs
    df['hour'] = pd.to_datetime(df['time'], errors='coerce').dt.hour
    df['_base_user'] = df['user'].apply(lambda u: u[:m.start()] if (m := _PERIOD_RE.search(u)) else u)
    hourly = df.groupby('_base_user')['hour'].value_counts().unstack(fill_value=0)
    hourly = hourly.reindex(columns=range(24), fill_value=0)

    vec_df = hourly.div(hourly.sum(axis=1), axis=0).fillna(0)
    vec_df = vec_df.reindex(user_docs['user'], fill_value=0)

    user_vectors = vec_df.values.astype(np.float64)
    feature_names = [f'h{i:02d}' for i in range(24)]
    return feature_names, user_vectors, user_docs



def extract_monthly_keywords(user_docs, stopwords, n_keywords=20, n_rare=10, max_features=5000, max_months=0, random_state = None):
    from sklearn.feature_extraction.text import TfidfVectorizer
    import random
    user_docs = user_docs.copy()
    has_period = any('@' in u for u in user_docs['user'])
    if not has_period:
        return {}
    if random_state is None:
        random_state = 42
    elif random_state == "random":
        random_state = random.randint(0, 1000000)
        print(f"随机种子：{random_state}")
    elif isinstance(random_state, str) and random_state.isdigit():
        random_state = int(random_state)
    else:
        print(f"错误：未知随机种子类型")
        print(random_state)

    if max_months > 0:
        user_docs['_tmp_key'] = user_docs['user'].apply(lambda u: extract_user_key(u))
        sampled = []
        for _,grp in user_docs.groupby('_tmp_key'):
            if len(grp) > max_months:
                grp = grp.sample(n=max_months, random_state = random_state)
            sampled.append(grp)
        user_docs = pd.concat(sampled)
        user_docs = user_docs.reset_index(drop=True)
        del user_docs['_tmp_key']

    user_docs['tokens'] = user_docs['all_text'].apply(
        lambda text: tokenize(text, stopwords)
    )
    vectorizer = TfidfVectorizer(max_features=max_features, max_df=0.8)
    tfidf_matrix = vectorizer.fit_transform(user_docs['tokens'])
    feature_names = vectorizer.get_feature_names_out()
    raw = {}
    for idx, row in user_docs.iterrows():
        base_key = extract_user_key(row['user'])
        period = extract_period(row['user'])
        vec = tfidf_matrix[idx].toarray()[0]
        top_indices = vec.argsort()[-n_keywords:][::-1]
        top_kw = {feature_names[i] for i in top_indices if vec[i] > 0}
        if base_key not in raw:
            raw[base_key] = {}
        raw[base_key][period] = top_kw        
    result = {}
    for base_key, periods in raw.items():
        all_period_name = list(periods.keys())
        n_months = len(all_period_name)
        result[base_key] = {}
        word_month_count = {}
        for kws in periods.values():
            for kw in kws:
                word_month_count[kw] = word_month_count.get(kw, 0) + 1
        
        for period, kws in periods.items():
            high_kw = kws
            rare_kw = {w for w in kws if word_month_count.get(w, 0) == 1}
            stable_kw = {w for w in kws if word_month_count.get(w, 0) >= max(2, n_months // 2)}

            result[base_key][period] = {
                'high': high_kw,
                'rare': rare_kw,
                'stable': stable_kw,
            }
    return result




def extract_features(docs_path=None, method='tfidf',
                        stopwords_path=None, max_features=5000,
                        analyzer='word',
                        style_patterns=None):
    data_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if docs_path is None:
        docs_path = os.path.join(data_dir, 'outputs', 'user_documents.csv')
    user_docs = pd.read_csv(docs_path)

    if user_docs.empty:
        print("错误：user_documents.csv 为空")
        return None, None, None    
    if method == "tfidf":
        if stopwords_path is None:
            stopwords_path = os.path.join(data_dir, 'stopwords.txt')
        stopwords = load_stopwords(stopwords_path)
        return build_tfidf(user_docs, stopwords, max_features = max_features, analyzer = analyzer)
    elif method == "style":
        return build_style(user_docs, style_patterns)
    elif method == "timeslice":
        return build_timeslice(user_docs)
    else:
        print(f"错误：未知方法 {method}")
        return None, None, None