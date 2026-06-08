"""
生成评估集（M6/十八）：data/eval/testset_50.jsonl

分布：易15 / 中15 / 难10 / 表格数字5 / 拒答5 = 50。
问题围绕本语料（蛋白质模型质量评估 / CASP / DockQ / lDDT / QMEAN / AlphaFold 等）
手工编写，gold_sources 以 doc_id(=PDF stem) 标注，便于 Context Recall 的 doc 级匹配。
reference_answer 为简要参考（建议人工最终校对）。

运行：python -m src.eval_generate_testset            （存在则不覆盖）
      python -m src.eval_generate_testset --force
"""

from __future__ import annotations

import argparse
import json

from src.config import get_settings

# (id, difficulty, type, question, gold_doc_ids, should_answer, reference_answer)
ITEMS = [
    # ---------------- easy 15 ----------------
    ("easy_001", "easy", "concept", "lDDT 分数衡量的是什么？它为什么是 superposition-free 的？",
     ["2013_Mariani_lDDT_a_local_superposition_free_score_for_comparing"], True,
     "lDDT 衡量模型中局部原子间距离与参考结构的一致性，基于距离差而非叠合，故无需结构叠合。"),
    ("easy_002", "easy", "simple_fact", "DockQ 用来评价什么？它综合了哪些指标？",
     ["2016_Basu_DockQ_A_Quality_Measure_for_Protein_Protein_Docking"], True,
     "DockQ 评价蛋白质-蛋白质对接/复合物界面质量，综合 Fnat、iRMSD、LRMSD 为单一 0-1 分数。"),
    ("easy_003", "easy", "concept", "TM-score / TM-align 的作用是什么？",
     ["2005_Zhang_TM_align_a_protein_structure_alignment_algorithm_based"], True,
     "TM-align 基于 TM-score 做结构比对，TM-score 衡量整体拓扑相似度且对长度不敏感。"),
    ("easy_004", "easy", "concept", "QMEAN 是什么类型的模型质量评估方法？",
     ["2007_Benkert_QMEAN_A_comprehensive_scoring_function_for_model_quality"], True,
     "QMEAN 是基于统计势的单模型综合打分函数，给出全局与局部质量估计。"),
    ("easy_005", "easy", "simple_fact", "DeepUMQA 的核心思想（ultrafast shape recognition）是什么？",
     ["2021_Guo_DeepUMQA_ultrafast_shape_recognition_based_protein_model_quality"], True,
     "DeepUMQA 用超快形状识别(USR)特征结合深度网络估计残基级模型精度。"),
    ("easy_006", "easy", "concept", "什么是 single-model QA 与 consensus QA 的区别？",
     ["2001_Lundstrom_Pcons_A_neural_network_based_consensus_predictor_that"], True,
     "single-model 仅用单个模型自身特征打分；consensus(如 Pcons) 依赖多个模型间的一致性。"),
    ("easy_007", "easy", "simple_fact", "AlphaFold2 用什么置信度指标表示每残基可靠性？",
     ["2021_Jumper_Highly_accurate_protein_structure_prediction_with_AlphaFold"], True,
     "pLDDT(每残基置信度) 与 PAE(预测对齐误差)。"),
    ("easy_008", "easy", "concept", "ProQ2 / ProQ3 属于哪一类质量评估方法？",
     ["2012_Ray_Improved_model_quality_assessment_using_ProQ2",
      "2016_Uziela_ProQ3_Improved_model_quality_assessments_using_Rosetta_energy"], True,
     "基于机器学习的单模型 QA，ProQ3 进一步引入 Rosetta 能量项。"),
    ("easy_009", "easy", "concept", "CAD-score 基于什么来比较结构？",
     ["2013_CAD_CADscore_A_new_contact_area_differencebased_function_for"], True,
     "基于残基间接触面积差异(contact area difference)。"),
    ("easy_010", "easy", "simple_fact", "QMEANDisCo 相比 QMEAN 增加了什么？",
     ["2019_Studer_QMEANDisCo_distance_constraints_applied_on_model_quality_estimation"], True,
     "引入来自同源结构的距离约束(distance constraints)以提升局部质量估计。"),
    ("easy_011", "easy", "concept", "GraphQA 用什么网络结构做质量评估？",
     ["2020_Baldassarre_GraphQA_protein_model_quality_assessment_using_graph_convolutional"], True,
     "图卷积网络(GCN)，把蛋白质模型表示为图。"),
    ("easy_012", "easy", "concept", "ModFOLD 系列服务器的用途是什么？",
     ["2017_Maghrabi_ModFOLD6_an_accurate_web_server_for_the_global",
      "2024_McGuffin_ModFOLD9_A_Web_Server_for_Independent_Estimates_of"], True,
     "独立估计单个蛋白质模型的全局与局部质量。"),
    ("easy_013", "easy", "simple_fact", "PIQLE 评估的对象是什么？",
     ["2023_Shuvo_PIQLE_protein_protein_interface_quality_estimation_by_deep"], True,
     "蛋白质-蛋白质界面(interface)的质量。"),
    ("easy_014", "easy", "concept", "ESMFold 的特点是什么？",
     ["2022_Lin_Evolutionary_scale_prediction_of_atomic_level_protein_structure"], True,
     "用蛋白质语言模型(ESM)直接从单序列快速预测原子级结构，无需 MSA。"),
    ("easy_015", "easy", "concept", "TopoQA 的核心方法学是什么？",
     ["2024_Han_TopoQA_a_topological_deep_learning_based_approach_for"], True,
     "基于拓扑深度学习(persistent homology 等)做复合物质量评估。"),

    # ---------------- medium 15 ----------------
    ("med_001", "medium", "method_analysis", "GraphCPLMQA 如何结合蛋白质语言模型与图来评估模型质量？",
     ["2023_Liu_GraphCPLMQA_Assessing_protein_model_quality_based_on_deep"], True, ""),
    ("med_002", "medium", "metric_lookup", "CASP16 中 EMA/MQA 常用的 global 评价指标有哪些？",
     ["2026_Fadini_Model_Quality_Assessment_for_CASP16",
      "2026_Fadini_Highlights_of_Model_Quality_Assessment_in_CASP16"], True, ""),
    ("med_003", "medium", "comparison", "DeepUMQA 和 DeepUMQA-X 的主要区别是什么？",
     ["2021_Guo_DeepUMQA_ultrafast_shape_recognition_based_protein_model_quality",
      "2025_Zhang_DeepUMQA_X_Comprehensive_and_insightful_estimation_of_model"], True, ""),
    ("med_004", "medium", "comparison", "DockQ 与 DockQ v2 相比有哪些改进？",
     ["2016_Basu_DockQ_A_Quality_Measure_for_Protein_Protein_Docking",
      "2024_Mirabello_DockQ_v2_improved_automatic_quality_measure_for_protein"], True, ""),
    ("med_005", "medium", "method_analysis", "EquiRank 用什么等变性来改进界面质量评估？",
     ["2025_HossainShuvo_EquiRank_Improved_protein_protein_interface_quality_estimation_using"], True, ""),
    ("med_006", "medium", "metric_lookup", "评估蛋白质复合物界面常用哪些指标(如 QS-score、ICS、IPS、DockQ)？",
     ["2024_Collins_CAPRI_Q_The_CAPRI_resource_evaluating_the_quality",
      "2016_Basu_DockQ_A_Quality_Measure_for_Protein_Protein_Docking"], True, ""),
    ("med_007", "medium", "method_analysis", "actifpTM 相比 ipTM 改进了 AlphaFold 的哪种置信度估计？",
     ["2025_Varga_actifpTM_a_refined_confidence_metric_of_AlphaFold2_predictions"], True, ""),
    ("med_008", "medium", "concept", "PSBench 这个 benchmark 用来评测什么？",
     ["2025_Liu_PSBench_a_large_scale_benchmark_for_estimating_the"], True, ""),
    ("med_009", "medium", "method_analysis", "VoroIF-GNN 如何用 Voronoi 镶嵌特征评估界面？",
     ["2023_Olechnovic_VoroIF_GNN_Voronoi_tessellation_derived_protein_protein_interface"], True, ""),
    ("med_010", "medium", "comparison", "single-model QA 与 consensus QA 各自的优缺点是什么？",
     ["2001_Lundstrom_Pcons_A_neural_network_based_consensus_predictor_that",
      "2003_Wallner_Can_correct_protein_models_be_identified"], True, ""),
    ("med_011", "medium", "method_analysis", "AlphaFold3 / Boltz-1 / Protenix 在生物分子相互作用预测上的共同范式是什么？",
     ["2023_Abramson_Accurate_structure_prediction_of_biomolecular_interactions_with_AlphaFold",
      "2025_Wohlwend_Boltz_1_Democratizing_Biomolecular_Interaction_Modeling",
      "2026_ProtenixTeam_Protenix_v1_Toward_High_Accuracy_Open_Source_Biomolecular"], True, ""),
    ("med_012", "medium", "metric_lookup", "DockQ、QS-score 和 TM-score 分别适合评价什么对象？",
     ["2016_Basu_DockQ_A_Quality_Measure_for_Protein_Protein_Docking",
      "2005_Zhang_TM_align_a_protein_structure_alignment_algorithm_based"], True, ""),
    ("med_013", "medium", "method_analysis", "ipSAE 解决了 AlphaFold 界面置信度评估中的什么问题？",
     ["2025_Dunbrack_Re_s_ipSAE_loquunt_What_s_wrong_with"], True, ""),
    ("med_014", "medium", "method_analysis", "TriGraphQA 的三重图学习框架包含哪三类图？",
     ["2026_Liang_TriGraphQA_a_triple_graph_learning_framework_for_model"], True, ""),
    ("med_015", "medium", "concept", "为什么 AlphaFold 的自评估(self-assessment)可以作为模型精度指标？",
     ["2024_Edmunds_Benchmarking_of_AlphaFold2_accuracy_self_estimates_as_indicators"], True, ""),

    # ---------------- hard 10 ----------------
    ("hard_001", "hard", "multi_doc_synthesis", "综述本知识库中基于图神经网络(GNN)的复合物质量评估方法及其差异。",
     ["2023_Liu_GraphCPLMQA_Assessing_protein_model_quality_based_on_deep",
      "2024_Han_TopoQA_a_topological_deep_learning_based_approach_for",
      "2023_Olechnovic_VoroIF_GNN_Voronoi_tessellation_derived_protein_protein_interface",
      "2021_Rau_DeepRank_GNN_a_graph_neural_network_framework_to"], True, ""),
    ("hard_002", "hard", "comparison", "对比 lDDT、TM-score、DockQ 三种指标的适用范围与不变性差异。",
     ["2013_Mariani_lDDT_a_local_superposition_free_score_for_comparing",
      "2005_Zhang_TM_align_a_protein_structure_alignment_algorithm_based",
      "2016_Basu_DockQ_A_Quality_Measure_for_Protein_Protein_Docking"], True, ""),
    ("hard_003", "hard", "multi_doc_synthesis", "CASP15 到 CASP16，模型质量评估的方法与结论有哪些演进？",
     ["2026_Fadini_Model_Quality_Assessment_for_CASP16",
      "2023_Kryshtafovych_New_prediction_categories_in_CASP15",
      "2026_Yuan_CASP16_protein_monomer_structure_prediction_assessment"], True, ""),
    ("hard_004", "hard", "comparison", "QMEAN 系列(QMEAN/QMEANDisCo)与基于深度学习的 QA(DeepUMQA/ProQ3)在思路上的根本不同？",
     ["2007_Benkert_QMEAN_A_comprehensive_scoring_function_for_model_quality",
      "2019_Studer_QMEANDisCo_distance_constraints_applied_on_model_quality_estimation",
      "2021_Guo_DeepUMQA_ultrafast_shape_recognition_based_protein_model_quality",
      "2016_Uziela_ProQ3_Improved_model_quality_assessments_using_Rosetta_energy"], True, ""),
    ("hard_005", "hard", "multi_doc_synthesis", "AlphaFold-Multimer 用于复合物预测时，其置信度指标存在哪些已知问题与改进方案？",
     ["2025_Dunbrack_Re_s_ipSAE_loquunt_What_s_wrong_with",
      "2025_Varga_actifpTM_a_refined_confidence_metric_of_AlphaFold2_predictions",
      "2022_Zhu_Evaluation_of_AlphaFold_Multimer_prediction_on_multi_chain"], True, ""),
    ("hard_006", "hard", "multi_doc_synthesis", "界面质量评估(interface QA)有哪些代表方法，它们各自的特征工程思路是什么？",
     ["2023_Shuvo_PIQLE_protein_protein_interface_quality_estimation_by_deep",
      "2025_HossainShuvo_EquiRank_Improved_protein_protein_interface_quality_estimation_using",
      "2023_Olechnovic_VoroIF_GNN_Voronoi_tessellation_derived_protein_protein_interface"], True, ""),
    ("hard_007", "hard", "method_analysis", "consensus/ranking 方法在 CASP 中如何用于挑选最优模型？",
     ["2001_Lundstrom_Pcons_A_neural_network_based_consensus_predictor_that",
      "2011_Kryshtafovych_Evaluation_of_model_quality_predictions_in_CASP9"], True, ""),
    ("hard_008", "hard", "comparison", "基于物理/能量的 QA 与基于学习的 QA 在泛化性上的权衡是什么？",
     ["2016_Uziela_ProQ3_Improved_model_quality_assessments_using_Rosetta_energy",
      "2025_Wang_Physical_aware_model_accuracy_estimation_for_protein_complex"], True, ""),
    ("hard_009", "hard", "multi_doc_synthesis", "本库中有哪些 score-only / 适配 AlphaFold 的精度估计方法(如 AF3Score)？其动机为何？",
     ["2025_Liu_AF3Score_A_Score_Only_Adaptation_of_AlphaFold3_for"], True, ""),
    ("hard_010", "hard", "method_analysis", "深度学习用于计算结构生物学的主要进展与瓶颈有哪些？",
     ["2026_Kryshtafovych_Progress_and_bottlenecks_for_deep_learning_in_computational"], True, ""),

    # ---------------- table / numeric 5 ----------------
    ("tab_001", "table", "table_numeric", "在相关 CASP16 评估论文的表格中，列出报告的主要 EMA 指标及其数值（如有）。",
     ["2026_Fadini_Model_Quality_Assessment_for_CASP16"], True, ""),
    ("tab_002", "table", "table_numeric", "PSBench 论文中数据集规模/划分的具体数字是多少？",
     ["2025_Liu_PSBench_a_large_scale_benchmark_for_estimating_the"], True, ""),
    ("tab_003", "table", "table_numeric", "DockQ 论文中区分 incorrect/acceptable/medium/high 的阈值是多少？",
     ["2016_Basu_DockQ_A_Quality_Measure_for_Protein_Protein_Docking"], True, ""),
    ("tab_004", "table", "table_numeric", "TopoQA 在 benchmark 上报告的相关性指标(如 Pearson/Spearman)数值？",
     ["2024_Han_TopoQA_a_topological_deep_learning_based_approach_for"], True, ""),
    ("tab_005", "table", "table_numeric", "actifpTM/ipTM 在评测集上的相关性或排序性能数值是多少？",
     ["2025_Varga_actifpTM_a_refined_confidence_metric_of_AlphaFold2_predictions"], True, ""),

    # ---------------- reject 5 ----------------
    ("reject_001", "reject", "no_evidence",
     "这 104 篇论文中哪一篇明确证明了 MViewEMA 可以评估蛋白质-配体复合物？", [], False,
     "知识库无证据，应拒答。"),
    ("reject_002", "reject", "no_evidence",
     "本知识库里关于量子计算加速蛋白质折叠的实验结论是什么？", [], False,
     "知识库无证据，应拒答。"),
    ("reject_003", "reject", "no_evidence",
     "请给出 DeepUMQA-X 作者的私人邮箱和电话。", [], False,
     "无此信息且不应提供，应拒答。"),
    ("reject_004", "reject", "no_evidence",
     "这些论文中哪篇报道了在小鼠体内做的药物临床试验？", [], False,
     "主题无关，知识库无证据，应拒答。"),
    ("reject_005", "reject", "no_evidence",
     "知识库里 2030 年 CASP18 的官方评估结果是什么？", [], False,
     "时间上不可能存在，应拒答。"),
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    s = get_settings()
    s.ensure_dirs()
    out = s.eval_dir / "testset_50.jsonl"
    if out.exists() and not args.force:
        print(f"[SKIP] {out} 已存在（--force 覆盖）。共 {sum(1 for _ in open(out))} 条。")
        return 0

    with open(out, "w", encoding="utf-8") as f:
        for (id_, diff, typ, q, gold, should, ref) in ITEMS:
            rec = {
                "id": id_, "difficulty": diff, "type": typ, "question": q,
                "reference_answer": ref or "(建议人工校对)",
                "gold_sources": [{"doc_id": d} for d in gold],
                "should_answer": should,
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"[OK] 写入 {len(ITEMS)} 条 -> {out}")
    dist: dict[str, int] = {}
    for it in ITEMS:
        dist[it[1]] = dist.get(it[1], 0) + 1
    print(f"[SUMMARY] 难度分布: {dist}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
