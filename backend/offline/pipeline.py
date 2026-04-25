"""
FunRec 离线流水线

用于执行特征预处理、模型训练、数据导入和模型部署的离线任务。
"""

import argparse
from offline.feature.preprocess_retrieval import run_retrieval_preprocessing 
from offline.feature.preprocess_ranking import run_ranking_preprocessing
from offline.training.train_retrieval import run_retrieval_training
from offline.training.train_ranking import run_ranking_training
from offline.storage.redis_ingest import ingest_to_redis
from offline.storage.local_deploy import deploy_local

def main():
    #创建命令行参数解析器
    parser=argparse.ArgumentParser(description="FunRec 离线流水线") 
    #添加命令行参数，用于指定要执行的步骤，默认执行所有步骤
    parser.add_argument("--steps", type=str, default="all", help="要执行的步骤，可选值：all, preprocess,train, ingest, deploy")
    #添加命令行参数，用于清空 redis 数据库
    parser.add_argument("--flush-redis", action="store_true", help="清空 redis 数据库")
    #解析命令行参数
    args=parser.parse_args()

    #将steps参数按逗号分割成列表,例如，如果用户输入 --steps preprocess,train ，则 steps 会变成 ["preprocess", "train"] 。
    steps=args.steps.split(",")
    if "all" in steps:
        #如果指定了 all ，则执行一下所有步骤分别是 召回模型的特征处理、排序模型的特征处理、召回模型的训练、排序模型的训练、数据导入到Redis、本地部署
        steps=["retrieval_preprocess","ranking_preprocess","retrieval_training","ranking_train","ingest","deploy"]
    
    if "retrieval_preprocess" in steps:
        run_retrieval_preprocessing()
    if "ranking_preprocess" in steps:
        run_ranking_preprocessing()
    if "retrieval_training" in steps:
        run_retrieval_training()
    if "ranking_train" in steps:
        run_ranking_training()
    if "ingest" in steps:
        ingest_to_redis(flush=args.flush_redis)
    if "deploy" in steps:
        deploy_local()

if __name__ == "__main__":
    main()