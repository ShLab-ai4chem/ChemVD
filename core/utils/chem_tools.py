import pandas as pd
import json


def _require_rdkit():
    try:
        from rdkit import Chem  # type: ignore
        from rdkit.Chem import AllChem  # type: ignore
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "rdkit is required for chemistry utilities such as SMILES canonicalization."
        ) from exc
    return Chem, AllChem


def canonicalize_smiles(smiles):
    """Return RDKit canonical SMILES, or None when the input is empty/invalid."""
    normalized = str(smiles or "").strip()
    if not normalized:
        return None

    Chem, _ = _require_rdkit()
    mol = Chem.MolFromSmiles(normalized)
    if mol is None:
        return None
    return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)


def create_reaction_smiles_by_str(reactant_smiles_list, product_smiles_list):
    if not reactant_smiles_list or not product_smiles_list:
        raise ValueError("反应物和产物列表不能为空")
    
    # 清理SMILES字符串（去除空白字符）
    clean_reactants = [item['smiles'].strip() for item in reactant_smiles_list if item['smiles'].strip()]
    clean_products = [item['smiles'].strip() for item in product_smiles_list if item['smiles'].strip()]
    
    if not clean_reactants or not clean_products:
        raise ValueError("清理后反应物或产物列表为空")
    
    # 使用点号连接多个反应物/产物
    reactants_part = ".".join(clean_reactants)
    products_part = ".".join(clean_products)
    
    # 构建反应SMARTS: 反应物>>产物
    reaction_smarts = f"{reactants_part}>>{products_part}"
    
    return reaction_smarts

def create_reaction_smiles(reactants_smiles, products_smiles):
    """
    从反应物和产物的SMILES创建反应式
    """
    Chem, AllChem = _require_rdkit()

    # 创建反应物分子对象
    reactants = []
    for smi in reactants_smiles:
        mol = Chem.MolFromSmiles(smi)
        reactants.append(mol)
    
    # 创建产物分子对象
    products = []
    for smi in products_smiles:
        mol = Chem.MolFromSmiles(smi)
        products.append(mol)
    
    # 创建化学反应
    reaction = AllChem.ChemicalReaction()
    
    # 添加反应物
    for reactant in reactants:
        reaction.AddReactantTemplate(reactant)
    
    # 添加产物
    for product in products:
        reaction.AddProductTemplate(product)
    
    # 生成反应式的SMILES表示
    reaction_smiles = AllChem.ReactionToSmiles(reaction)
    
    return reaction_smiles


def analynize_smiles(smiles):
    _, AllChem = _require_rdkit()
    # 分离核心SMILES和附加信息
    core_smiles = smiles.split('|')[0].strip()

    # 解析反应
    rxn = AllChem.ReactionFromSmarts(core_smiles, useSmiles=True)

    reactants = [rxn.GetReactantTemplate(i) for i in range(rxn.GetNumReactantTemplates())]
    agents = [rxn.GetAgentTemplate(i) for i in range(rxn.GetNumAgentTemplates())]
    products = [rxn.GetProductTemplate(i) for i in range(rxn.GetNumProductTemplates())]
    
    return reactants, products, agents

def get_reaction_without_agents(smiles):
    """生成只包含反应物和产物的SMILES"""
    _, AllChem = _require_rdkit()
    # 分离核心SMILES
    core_smiles = smiles.split('|')[0].strip()
    
    # 解析反应
    rxn = AllChem.ReactionFromSmarts(core_smiles, useSmiles=True)
    
    # 生成反应物SMILES
    reactant_smiles = []
    for i in range(rxn.GetNumReactantTemplates()):
        mol = rxn.GetReactantTemplate(i)
        reactant_smiles.append(AllChem.MolToSmiles(mol))
    
    # 生成产物SMILES
    product_smiles = []
    for i in range(rxn.GetNumProductTemplates()):
        mol = rxn.GetProductTemplate(i)
        product_smiles.append(AllChem.MolToSmiles(mol))
    
    new_smiles = f"{'.'.join(reactant_smiles)}>>{'.'.join(product_smiles)}"
    
    return new_smiles

def read_smi_file(file_path):
    df = pd.read_csv(file_path, sep='\t')
    print(f"smi文件共计{len(df)}条数据")
    df = df[['#SMILES', 'NameRxnDef']]
    
    # 按反应类型分组SMILES
    grouped_data = {}
    
    for _, row in df.iterrows():
        reaction_type = row['NameRxnDef']
        reactions_smiles = get_reaction_without_agents(row['#SMILES'])

        if pd.notna(reaction_type) and pd.notna(reactions_smiles):
            reaction_type = str(reaction_type).strip()
            
            if reaction_type not in grouped_data:
                grouped_data[reaction_type] = []
            
            # 防止重复添加相同的SMILES（可选）
            if reactions_smiles not in grouped_data[reaction_type]:
                grouped_data[reaction_type].append(reactions_smiles)

    return grouped_data
    Chem, AllChem = _require_rdkit()
