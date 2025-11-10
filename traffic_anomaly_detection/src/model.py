from tab_transformer_pytorch import TabTransformer
import torch.nn as nn

def build_model(config, categories):
    """
    工厂函数，用于构建Tab-Transformer模型。

    :param config: 包含模型超参数的配置字典。
    :param categories: 一个元组列表，每个元组包含一个类别特征的唯一值数量。
    :return: TabTransformer模型实例。
    """
    model_params = config['model_params']
    
    model = TabTransformer(
        categories=categories, 
        num_continuous=len(config['data_preprocessing']['numerical_features']),
        dim=model_params['dim'],
        depth=model_params['depth'],
        heads=model_params['heads'],
        attn_dropout=model_params['attn_dropout'],
        ff_dropout=model_params['ff_dropout'],
        mlp_hidden_mults=tuple(model_params['mlp_hidden_mults']),
        mlp_act=nn.ReLU() if model_params['mlp_act'] == 'ReLU' else None, # 简单示例，可以扩展
        dim_out=1 # 输出维度为1，用于二元分类
    )
    
    return model