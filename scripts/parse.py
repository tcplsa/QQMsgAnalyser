import re
import os
import glob
import html
import pandas as pd

SYSTEM_QQ = {'10000', '1000000'}

INVALID_PATTERNS_DEFAULT = [
    r'\[图片\]', r'\[表情\]', r'\[文件\]', r'\[视频\]', r'\[动画表情\]',
    r'撤回了一条消息',
    r'加入了群聊',
    r'请使用最新版手机QQ体验新功能',
    r'请使用新版手机QQ查收红包',
    r'暂不支持该消息类型',
    r'你已经是群成员了',
    r'修改了群名称为',
    r'加入本群',
    r'被设为了精华消息',
    r'领取了.*红包',
    r'红包.*被领完',
    r'运气王',
    r'的消息被设为了精华消息',
    r'群主已禁止',
    r'邀请.*加入了本群',
    r'你和.*有.*个共同好友',
    r'^\.$',
]

def parse_qq_txt(filepath, group=None):
    """
    解析QQ导出的TXT聊天记录，返回 (time, user, msg, raw_user, qq, group) 的 DataFrame
    使用贪婪匹配的 (.+) 来兼容昵称中含特殊字符的情况。
    """
    pattern = r'^(\d{4}-\d{2}-\d{2} \d{1,2}:\d{1,2}:\d{1,2}) (.+)\((\d+)\)$'
    records = []
    skipped = 0

    with open(filepath, 'r', encoding='utf-8') as f:
        lines = f.readlines()

    current_time = None
    current_user = None
    current_qq = None
    current_msg_lines = []

    for line in lines:
        line = line.strip()
        if not line:
            continue

        match = re.match(pattern, line)
        if match:
            if current_user is not None:
                msg_text = ' '.join(current_msg_lines).strip()
                if msg_text:
                    records.append((current_time, current_user, current_qq, msg_text))
                else:
                    skipped += 1
            current_time = match.group(1).strip()
            current_user = match.group(2).strip()
            current_qq = match.group(3).strip()
            current_msg_lines = []
        else:
            current_msg_lines.append(line)

    if current_user is not None:
        msg_text = ' '.join(current_msg_lines).strip()
        if msg_text:
            records.append((current_time, current_user, current_qq, msg_text))
        else:
            skipped += 1

    df = pd.DataFrame(records, columns=['time', 'raw_user', 'qq', 'msg'])
    df['group'] = group if group else ''
    df['user'] = df['raw_user'] + '[' + df['group'] + ']'

    print(f"  {os.path.basename(filepath)} → {len(df)} 条消息（跳过 {skipped} 条空消息）")
    return df

def parse_all_groups(data_dir, glob_pattern='*.txt'):
    """扫描 data 目录下所有聊天记录文件，合并为一个 DataFrame"""
    files = sorted(glob.glob(os.path.join(data_dir, glob_pattern)))
    if not files:
        print(f"未在 {data_dir} 下找到任何 {glob_pattern} 文件")
        return pd.DataFrame(columns=['user', 'msg', 'raw_user', 'qq', 'group'])

    print(f"找到 {len(files)} 个聊天记录文件：")
    dfs = []
    for fp in files:
        group = os.path.splitext(os.path.basename(fp))[0]
        df = parse_qq_txt(fp, group=group)
        dfs.append(df)

    result = pd.concat(dfs, ignore_index=True)
    print(f"合并后共 {len(result)} 条消息")

    result = _merge_same_qq_users(result)
    return result

def _merge_same_qq_users(df):
    """合并同群同QQ但不同昵称的用户，取消息数最多的昵称作为显示名，不合并消息"""
    if df.empty:
        return df

    df['user_id'] = df['qq'] + '@' + df['group']

    name_map = (
        df.groupby('user_id')['raw_user']
        .apply(lambda x: x.value_counts().index[0])
        .to_dict()
    )
    df['raw_user'] = df['user_id'].map(name_map)
    df['user'] = df['raw_user'] + '[' + df['group'] + ']'

    result = df.drop(columns=['user_id']).copy()
    return result

def decode_html_entities(text):
    """解码消息中的 HTML 实体（如 &quot; \u2192 "）"""
    if isinstance(text, str):
        return html.unescape(text)
    return text


def clean_messages(df, invalid_patterns=None):
    """清洗消息 DataFrame，去除系统消息和过短消息"""
    if invalid_patterns is None:
        invalid_patterns = INVALID_PATTERNS_DEFAULT

    df = df.copy()
    df['msg'] = df['msg'].apply(decode_html_entities)
    df['raw_user'] = df['raw_user'].apply(decode_html_entities)
    df['user'] = df['raw_user'] + '[' + df['group'] + ']'

    for pat in invalid_patterns:
        df = df[~df['msg'].str.contains(pat, na=False, regex=True)]

    df = df[df['msg'].str.strip().str.len() > 1]

    system_mask = df['qq'].isin(SYSTEM_QQ)
    n_system = system_mask.sum()
    if n_system:
        df = df[~system_mask]
        print(f"  已移除 {n_system} 条系统消息")
    return df

def _add_period(df):
    """从时间戳提取时间段，添加 period 列"""
    df = df.copy()
    df['ts'] = pd.to_datetime(df['time'], errors='coerce')
    df['period'] = df['ts'].dt.strftime('%Y-%m')
    return df


def build_user_documents(df, min_msg_count=8):
    """将每个用户的消息聚合成一篇文档，并过滤发言过少的用户"""
    df = _add_period(df)
    df['user'] = df['user'] + '@' + df['period']

    user_docs = (
        df.groupby('user')['msg']
        .apply(lambda msgs: ' '.join(msgs))
        .reset_index()
    )
    user_docs.columns = ['user', 'all_text']

    user_msg_counts = df.groupby('user').size()
    active_users = user_msg_counts[user_msg_counts >= min_msg_count].index
    user_docs = user_docs[user_docs['user'].isin(active_users)]

    return user_docs


def export_to_csv(df, user_docs, output_dir):
    """将清洗后的消息和用户文档导出为 CSV"""
    os.makedirs(output_dir, exist_ok=True)

    msg_path = os.path.join(output_dir, 'cleaned_messages.csv')
    df.to_csv(msg_path, index=False, encoding='utf-8-sig')
    print(f"消息明细已导出至: {msg_path}")

    docs_path = os.path.join(output_dir, 'user_documents.csv')
    user_docs.to_csv(docs_path, index=False, encoding='utf-8-sig')
    print(f"用户文档已导出至: {docs_path}  ({len(user_docs)} 个用户)")

    info_path = os.path.join(output_dir, 'user_info.csv')
    info = user_docs['user'].str.extract(r'^(.+?)\[(.+)\]$')
    info.columns = ['raw_user', 'group']
    info['user'] = user_docs['user']
    info.to_csv(info_path, index=False, encoding='utf-8-sig')
    print(f"用户映射信息已导出至: {info_path}  ({len(info)} 个用户)")

    qq_map_path = os.path.join(output_dir, 'user_qq_map.csv')
    qq_map = df[['user', 'qq']].drop_duplicates(subset='user')
    qq_map.to_csv(qq_map_path, index=False, encoding='utf-8-sig')
    print(f"用户QQ映射表已导出至: {qq_map_path}  ({len(qq_map)} 个用户)")


def reading_files(data_dir=None, output_dir=None, min_msg_count=8, monthly=None):
    if data_dir is None:
        data_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    input_dir = os.path.join(data_dir, 'data')
    if output_dir is None:
        output_dir = os.path.join(data_dir, 'outputs')

    df = parse_all_groups(input_dir)
    if df.empty:
        print("错误：没有解析到任何消息")
        return None, None

    df = clean_messages(df)
    print(f"清洗后剩余 {len(df)} 条消息")

    user_docs = build_user_documents(df, min_msg_count=min_msg_count)
    print(f"保留了 {len(user_docs)} 个活跃用户（每人至少 {min_msg_count} 条消息）")

    if monthly:
        df = _add_period(df)
        df['user'] = df['user'] + '@' + df['period']

    export_to_csv(df, user_docs, output_dir)
    return df, user_docs


def main():
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == 'monthly':
        reading_files(monthly = 1)
    else:
        reading_files()


if __name__ == '__main__':
    main()

