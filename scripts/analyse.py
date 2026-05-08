import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

def print_help():
    print("Usage: analyse.py [options] <input_file> <output_file>")
    print("Options:")
    print("--style: enable style analysis mode")
    print("--no-style: disable style analysis mode")
    print("--timeslice: enable timeslice analysis mode")
    print("--no-timeslice: disable timeslice analysis mode")
    print("--tf: enable TF-IDF analysis mode")
    print("--no-tf: disable TF-IDF analysis mode")
    print("--monthly=avg/pulse: enable monthly analysis mode with average or pulse")
    print("--max-months=: set max months to")
    print("--random=: set random seed(int) or 'random'")
    print("--weights=weights: set weights")
    print("--debuging: enable debuging")
    print("fast: using exsisting data files")
    print("--help: print help message")
    print("--group=all/same/cross: set group mode")
    print("selecting at least one analysis mode is required")

from parse import reading_files
from calc import calculate_similarity_matrix

def main():
    Groupmode = {"all", "same", "cross"}
    group_mode = "all"
    style = 0     #0: off, 1: on
    timeslice = 0 #0: off, 1: on
    tfidf = 1 #0: off, 1: on
    monthly = "disable" #avg, pulse
    max_months = 12
    debuging = 0
    weights = None
    threshold = 0.1 #0-1
    top_n = 30
    fast = 0
    random = None
    args = sys.argv[1:]
    for arg in args:
        if arg in Groupmode:
            group_mode = arg
        elif arg == "--style":
            style = 1
        elif arg == "--no-style":
            style = 0
        elif arg == "--timeslice":
            timeslice = 1
        elif arg == "--no-timeslice":
            timeslice = 0
        elif arg == "--tf":
            tfidf = 1
        elif arg == "--no-tf":
            tfidf = 0
        elif arg == "fast":
            fast = 1
        elif arg == "monthly":
            monthly = "pulse"
        elif arg.startswith('--monthly='):
            monthly = arg.split('=', 1)[1]
        elif arg.startswith('--max-months='):
            max_months = int(arg.split('=', 1)[1])
        elif arg.startswith('--random='):
            random = arg.split('=', 1)[1]
        elif arg.startswith('--weights='):
            weights = arg.split('=', 1)[1]
        elif arg.startswith('--help'):
            print_help()
            sys.exit(0)
        elif arg == "--debuging":
            debuging = 1
        else:
            print("Error: unknown option " + arg)
            print("Using --help for more information.")
            sys.exit(1)
    if not (style or timeslice or tfidf or monthly != "disable"):
        print("Error: no analysis enabled.")
        print("Using --help for more information.")
        sys.exit(1)
        
    if monthly != "avg" and monthly != "pulse":
        print("Error: unknown option " + arg)
        sys.exit(1)

    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    outputs_dir = os.path.join(project_root, 'outputs')
    if not os.path.exists(outputs_dir):
        os.makedirs(outputs_dir)
    
    df, user_docs = reading_files(min_msg_count=8, monthly=(1 if monthly != "disable" else 0))
    if df is None or user_docs is None or df.empty or user_docs.empty:
        print("错误：没有足够的用户数据，分析终止。")
        sys.exit(1) 

    docs_path = os.path.join(outputs_dir, 'user_documents.csv')
    if monthly != "disable" and any ('@' in x for x in user_docs['user']):    #聚合版保留了时间戳，在汇总的时候要忽略时间戳汇总
        m_path = os.path.join(outputs_dir, 'user_documents_aggregated.csv') 
        user_docs_agg = user_docs.copy()
        user_docs_agg['base_key'] =user_docs_agg['user'].apply(
            lambda x: x.rsplit('@',1)[0] if '@' in x else x
        )
        user_docs_agg = (
            user_docs_agg.groupby('base_key')['all_text'].apply(lambda x: ' '.join(x)).reset_index()
        )
        user_docs_agg.columns = ['user', 'all_text']
        user_docs_agg.to_csv(m_path, index=False, encoding='utf-8-sig')
        if debuging:
            print(f"  聚合文档已保存至: {m_path} ({len(user_docs_agg)} 个用户)")
        docs_path = m_path

    sim_df = calculate_similarity_matrix(
        path=docs_path,
        threshold=threshold, top_n=30,
        group_mode=group_mode,
        style=style,
        timeslice=timeslice,
        tfidf=tfidf,
        monthly=monthly,
        weights=weights,
        max_months=max_months,
        random=random,
        debuging=debuging
    )
    if sim_df is None or sim_df.empty:
        print("错误：特征向量化或相似度计算失败。")
        sys.exit(1)

if __name__ == "__main__":
    main()