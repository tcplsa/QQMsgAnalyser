import os
import sys
from sklearn.metrics.pairwise import cosine_similarity
if sys.stdout.encoding and sys.stdout.encoding.upper() != 'UTF-8':
    try:
        import io
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    except Exception:
        pass

import pandas as pd
import numpy as np
import re
from extract import extract_features

_PERIOD_RE = re.compile(r'@(\d{4}-\d{2}(?:-\d{2})?)$')

def calculate_similarity(user_vectors, user_docs):
    """计算用户向量间的余弦相似度矩阵"""
    sim_matrix = cosine_similarity(user_vectors)
    sim_df = pd.DataFrame(
        sim_matrix,
        index=user_docs['user'],
        columns=user_docs['user']
    )
    return sim_df


def top_similar_pairs(sim_df, threshold=0.15, top_n=20, group_mode='all'):
    user_groups = {u: extract_group(u) for u in sim_df.index}
    pairs = filter_pairs_by_group(sim_df, user_groups, group_mode, threshold)
    return pairs[:top_n]

def filter_pairs_by_group(sim_df, user_groups, group_mode, threshold=0.15):
    """根据群组模式过滤用户对"""
    pairs = []
    users = sim_df.index.tolist()
    for i in range(len(users)):
        for j in range(i + 1, len(users)):
            u1, u2 = users[i], users[j]
            g1, g2 = user_groups[u1], user_groups[u2]

            if group_mode == 'same' and g1 != g2:
                continue
            if group_mode == 'cross' and g1 == g2:
                continue

            sim_val = sim_df.iloc[i, j]
            if sim_val > threshold:
                pairs.append((u1, u2, sim_val))

    pairs.sort(key=lambda x: x[2], reverse=True)
    return pairs


def _lookup_qq(user, qq_map):
    if user in qq_map:
        return qq_map[user]
    m = _PERIOD_RE.search(user)
    base = user[:m.start()] if m else user
    if base in qq_map:
        return qq_map[base]
    # 反过来：map 的 key 有 @period 但 user 没有
    for k, v in qq_map.items():
        mk = _PERIOD_RE.search(k)
        bk = k[:mk.start()] if mk else None
        if bk and bk == user:
            return v
    return ''

def format_user_display(user, qq_map):
    qq = _lookup_qq(user, qq_map)
    if qq:
        return f"{user} ({qq})"
    return user


def extract_group(user):
    m = _PERIOD_RE.search(user)
    base = user[:m.start()] if m else user
    m2 = re.search(r'\[([^]]+)\]$', base)
    return m2.group(1) if m2 else ''



def load_user_qq_map(path):
    df = pd.read_csv(path)
    return dict(zip(df['user'], df['qq']))

def calculate_similarity_matrix(path = None, threshold = 0.15, top_n = 30, group_mode = "all", style = 0, timeslice = 0, tfidf = 1, monthly = "disable",weights = None, max_months = 12, random = None, debuging = 0, random_state = None):
    method = []
    if style:
        method.append("style")
    if timeslice:
        method.append("timeslice")
    if tfidf:
        method.append("tfidf")
    if monthly != "disable":
        method.append("monthly")
    if len(method) == 0:
        tfidf = 1
        method.append("tfidf")
    if weights:
        if isinstance(weights, str):
            w_list = [float(w.strip()) for w in weights.split(',')]
        else:
            w_list = list(weights)
        if len(method) > 1:
            w_list += [1.0] * (len(method) - len(w_list))
        total = sum(w_list)
        w_list = [w / total for w in w_list]
    else:
        if group_mode == 'same':
            weight_map = {
                frozenset({'style', 'timeslice', 'tfidf', 'monthly'}): {'style': 0.30, 'timeslice': 0.30, 'tfidf': 0.20, 'monthly': 0.20},
                frozenset({'style', 'timeslice', 'tfidf'}):            {'style': 0.40, 'timeslice': 0.40, 'tfidf': 0.20},
                frozenset({'style', 'timeslice', 'monthly'}):          {'style': 0.40, 'timeslice': 0.40, 'monthly': 0.02},
                frozenset({'style', 'tfidf', 'monthly'}):              {'style': 0.40, 'tfidf': 0.30, 'monthly': 0.30},
                frozenset({'timeslice', 'tfidf', 'monthly'}):          {'timeslice': 0.40, 'tfidf': 0.30, 'monthly': 0.30},
                frozenset({'style', 'timeslice'}):                     {'style': 0.50, 'timeslice': 0.50},
                frozenset({'style', 'tfidf'}):                         {'style': 0.60, 'tfidf': 0.40},
                frozenset({'style', 'monthly'}):                       {'style': 0.60, 'monthly': 0.40},
                frozenset({'timeslice', 'tfidf'}):                     {'timeslice': 0.60, 'tfidf': 0.40},
                frozenset({'timeslice', 'monthly'}):                   {'timeslice': 0.60, 'monthly': 0.40},
                frozenset({'tfidf', 'monthly'}):                       {'tfidf': 0.50, 'monthly': 0.50},
            }
        else:
            weight_map = {
                frozenset({'style', 'timeslice', 'tfidf', 'monthly'}): {'style': 0.35, 'timeslice': 0.35, 'tfidf': 0.15, 'monthly': 0.15},
                frozenset({'style', 'timeslice', 'tfidf'}):            {'style': 0.40, 'timeslice': 0.40, 'tfidf': 0.200},
                frozenset({'style', 'timeslice', 'monthly'}):          {'style': 0.40, 'timeslice': 0.40, 'monthly': 0.2},
                frozenset({'style', 'tfidf', 'monthly'}):              {'style': 0.50, 'tfidf': 0.25, 'monthly': 0.25},
                frozenset({'timeslice', 'tfidf', 'monthly'}):          {'timeslice': 0.50, 'tfidf': 0.15, 'monthly': 0.25},
                frozenset({'style', 'timeslice'}):                     {'style': 0.50, 'timeslice': 0.50},
                frozenset({'style', 'tfidf'}):                         {'style': 0.70, 'tfidf': 0.30},
                frozenset({'style', 'monthly'}):                       {'style': 0.70, 'monthly': 0.30},
                frozenset({'timeslice', 'tfidf'}):                     {'timeslice': 0.70, 'tfidf': 0.30},
                frozenset({'timeslice', 'monthly'}):                   {'timeslice': 0.70, 'monthly': 0.30},
                frozenset({'tfidf', 'monthly'}):                       {'tfidf': 0.50, 'monthly': 0.50},
            }
        w_map = weight_map.get(frozenset(method))
        if w_map:
            w_list = [w_map[m] for m in method]
        else:
            w_list = [1.0 / len(method)] * len(method)
    
    segment_names = list(method)
    segment_weights = list(w_list)
    data_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    qq_map_path = os.path.join(data_dir, 'outputs', 'user_qq_map.csv')
    user_qq_map = load_user_qq_map(qq_map_path)
    
    all_segment_vecs = {}
    user_docs = None

    for m in method:
        if m == "monthly":
            continue
        vec_result = extract_features(path, m)
        if vec_result[0] is None:
            continue
        _, vecs, ud = vec_result
        if user_docs is None:
            user_docs = ud
        from scipy.sparse import issparse
        if issparse(vecs):
            vecs = vecs.toarray()
        norms = np.linalg.norm(vecs, axis = 1, keepdims=True)
        norms[norms == 0] = 1
        vecs = vecs / norms

        all_segment_vecs[m] = vecs

    monthly_vecs = None
    monthly_sim_mat = None
    if monthly != "disable" and user_docs is not None:
        monthly_path = os.path.join(data_dir, 'outputs', 'user_documents.csv')
        if not os.path.exists(monthly_path):
            monthly_path = path
        monthly_docs = pd.read_csv(monthly_path)

        if any ('@' in x for x in monthly_docs['user']):
            from extract import extract_monthly_keywords, load_stopwords
            sp = os.path.join(data_dir, 'stopwords.txt')
            stopwords = load_stopwords(sp)
            kw_map = extract_monthly_keywords(monthly_docs, stopwords, max_months = max_months, random_state = random_state)
            if debuging and kw_map:
                kw_rows = []
                for base_user, periods in kw_map.items():
                    for period, info in periods.items():
                        for kw in info['high']:
                            kw_rows.append({'user': base_user, 'period': period, 'keyword': kw})
                kw_debug_df = pd.DataFrame(kw_rows)
                kw_debug_path = os.path.join(data_dir, 'outputs', 'keywords_debug.csv')
                kw_debug_df.to_csv(kw_debug_path, index=False, encoding='utf-8-sig')
                print(f"关键词明细已导出至: {kw_debug_path} ({len(kw_debug_df)} 条)")
                user_samples = kw_debug_df['user'].drop_duplicates().sample(n=min(3, len(kw_debug_df['user'].drop_duplicates())), random_state=42)
                for u in user_samples:
                    sample = kw_debug_df[kw_debug_df['user'] == u]
                    print(f"  用户 {u} 的月度关键词:")
                    for period, grp in sample.groupby('period'):
                        print(f"    {period}: {', '.join(grp['keyword'])}")
            if kw_map:
                all_tagged = set()
                for periods in kw_map.values():
                    for period, info in periods.items():
                        for k in info['high']:
                            all_tagged.add(f"{k}@{period}")
                all_tagged = sorted(all_tagged)
                kw2idx_tagged = {kw: i for i, kw in enumerate(all_tagged)}
                n_tagged = len(all_tagged)
                n_cols = n_tagged
                monthly_vecs = np.zeros((len(user_docs), n_cols), dtype = np.float64)
                user_month_sets = [set() for _ in range(len(user_docs))]
                for i, row in enumerate(user_docs['user']):
                    bk = row[:_PERIOD_RE.search(row).start()] if _PERIOD_RE.search(row) else row
                    if bk in kw_map:
                        for period, info in kw_map[bk].items():   
                            user_month_sets[i].add(period)
                            for k in info['high']:
                                tag = f"{k}@{period}"
                                if tag in kw2idx_tagged:
                                    monthly_vecs[i, kw2idx_tagged[tag]] += 1.0
                norms_t = np.linalg.norm(monthly_vecs, axis = 1, keepdims = True)
                norms_t[norms_t == 0] = 1
                monthly_vecs = monthly_vecs / norms_t

                n_users = len(user_docs)
                monthly_sim_mat = np.zeros((n_users, n_users), dtype = np.float64)
                user_base_keys = []
                for u in user_docs['user']:
                    bk = u[:_PERIOD_RE.search(u).start()] if _PERIOD_RE.search(u) else u
                    user_base_keys.append(bk)

                for i in range(n_users):
                    for j in range(i + 1, n_users):
                        bk_i, bk_j = user_base_keys[i], user_base_keys[j]
                        kw_i = kw_map.get(bk_i, {})
                        kw_j = kw_map.get(bk_j, {})
                        periods_i = set(kw_i.keys())
                        periods_j = set(kw_j.keys())

                        if monthly == 'avg':
                            all_periods = periods_i | periods_j
                            if not all_periods:
                                continue
                            total = 0.0
                            for p in all_periods:
                                shared = len(kw_i.get(p, {}).get('high', set()) & kw_j.get(p, {}).get('high', set()))
                                total += min(shared / 3.0, 1.0)
                            monthly_sim_mat[i, j] = monthly_sim_mat[j, i] = total / len(all_periods)
                        else:
                            shared_periods = periods_i & periods_j
                            overlap_periods = {p for p in shared_periods if kw_i[p]['high'] & kw_j[p]['high']}
                            if not overlap_periods:
                                continue
                            total = 0.0
                            for p in overlap_periods:
                                shared = len(kw_i[p]['high'] & kw_j[p]['high'])
                                total += min(shared / 5.0, 1.0)
                            denom = len(overlap_periods) + len(periods_i | periods_j) * 0.1
                            monthly_sim_mat[i, j] = monthly_sim_mat[j, i] = total / denom

                np.fill_diagonal(monthly_sim_mat, 1.0)
                print(f"  月度关键词重叠相似度矩阵已计算 ({n_users} 个用户, {monthly} 模式)")

    if user_docs is None:
        print("错误：没有用户数据")
        return None
    
    combined = None
    seg_ranges = {}
    col_start = 0
    monthly_weight_norm = 0.0
    for m_name, m in zip(segment_names, segment_weights):
        if m_name == "monthly" and monthly_vecs is not None:
            monthly_weight_norm = m / sum(segment_weights)
            seg_ranges[m_name] = (-1, -1)
            continue
        elif m_name in all_segment_vecs:
            vecs = all_segment_vecs[m_name] * np.sqrt(m)
            n_cols = vecs.shape[1]
            seg_ranges[m_name] = (col_start, col_start + n_cols)
            col_start += n_cols
        else:
            continue

        if combined is None:
            combined = vecs
        else:
            combined = np.concatenate([combined, vecs], axis = 1)
    
    if combined is None:
        print("错误：未产生任何向量")
        return None
                
    if monthly in ('avg', 'pulse') and monthly_sim_mat is not None:
        other_sim_mat = cosine_similarity(combined)
        adjusted = (1 - monthly_weight_norm) * other_sim_mat + monthly_weight_norm * monthly_sim_mat
        np.fill_diagonal(adjusted, 1.0)
        sim_df = pd.DataFrame(adjusted, index=user_docs['user'], columns=user_docs['user'])
    else:
        sim_df = calculate_similarity(combined, user_docs)

    mode_labels = {'all': '混合', 'same': '同群', 'cross': '跨群'}
    label = mode_labels.get(group_mode, group_mode)
    weight_str = ' + '.join(f'{w:.2f}×{s}' for s, w in zip(segment_names, segment_weights))

    pairs = top_similar_pairs(sim_df, threshold=threshold, top_n=top_n,
                              group_mode=group_mode)

    print(f"\n{'='*70}")
    print(f"Top {top_n} 最相似用户对（{label}，{weight_str}，阈值>{threshold}）：")
    print(f"{'='*70}")
    if pairs:
        has_period = any('@' in u for u in sim_df.index)
        results_records = []
        for rank, (u1, u2, sim) in enumerate(pairs, 1):
            display1 = format_user_display(u1, user_qq_map)
            display2 = format_user_display(u2, user_qq_map)
            qq1 = _lookup_qq(u1, user_qq_map)
            qq2 = _lookup_qq(u2, user_qq_map)
            g1 = extract_group(u1)
            g2 = extract_group(u2)

            # 各维度拆解：在拼接向量中取对应段分别算余弦
            dim_strs = []
            dim_dict = {}
            for s_name, (c0, c1) in seg_ranges.items():
                name_label = {
                    'tfidf': 'TF-IDF', 'stylo': '词风', 'timepattern': '时段',
                    'sentence': '句向量', 'monthly': '月度'
                }.get(s_name, s_name)
                if c0 < 0:
                    i1 = sim_df.index.get_loc(u1)
                    i2 = sim_df.index.get_loc(u2)
                    dval = monthly_sim_mat[i1, i2]
                    dim_strs.append(f"  {name_label}: {dval:.4f}")
                else:
                    v1 = combined[sim_df.index.get_loc(u1), c0:c1]
                    v2 = combined[sim_df.index.get_loc(u2), c0:c1]
                    n1 = np.linalg.norm(v1)
                    n2 = np.linalg.norm(v2)
                    dval = float(np.dot(v1, v2) / (n1 * n2)) if n1 > 0 and n2 > 0 else 0.0
                    dim_strs.append(f"  {name_label}: {dval:.4f}")
                dim_dict[s_name] = round(dval, 4)

            same_group = '同群' if g1 == g2 else '跨群'


            print(f"  {rank:2d}. [{same_group}] {display1}")
            print(f"      <-> {display2}")
            print(f"      综合: {sim:.4f}")
            print(f"     " + ' | '.join(dim_strs))
            print()
            record = {
                'user1': u1, 'qq1': qq1, 'group1': g1,
                'user2': u2, 'qq2': qq2, 'group2': g2,
                'same_group': g1 == g2,
                'similarity': round(sim, 4),
            }
            record.update(dim_dict)
            results_records.append(record)
    else:
        print("  (无超过阈值的相似用户对)")
        results_records = []

    results_df = pd.DataFrame(results_records)
    results_path = os.path.join(data_dir, 'outputs', 'similar_pairs.csv')
    results_df.to_csv(results_path, index=False, encoding='utf-8-sig')
    print(f"相似用户对明细已保存至: {results_path}")

    output_path = os.path.join(data_dir, 'outputs', 'user_similarity_matrix.csv')
    sim_df.to_csv(output_path, encoding='utf-8-sig')
    print(f"\n相似度矩阵已保存至: {output_path}")
    print(f"矩阵形状: {sim_df.shape}")

    return sim_df
        
