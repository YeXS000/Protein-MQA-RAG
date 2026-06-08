# 示例查询结果（全量 104 篇语料）


## 查询 1: CASP 中 EMA/MQA 常用的 global 指标有哪些？

**拒答**: False | **best_score**: 0.822 (rerank)


**回答**:

在 CASP 的 EMA/MQA 评估中，global（全局）指标主要针对复合物模型，分为两个维度：整体拓扑（SCORE）和界面精度（QSCORE）。具体的常用指标如下：

- **SCORE（整体拓扑）**：常用 **TM-score** 和 **Oligo-GDTTS**，用于评估预测模型与参考结构在全局叠加下的结构相似性。
  - 来源：[来源4: 2026_Xie_Highly_Accurate_Estimation_of_the_Fold_Accuracy_of.pdf | Performance Comparison of DeepUMQA-Global with the CASP16 EMA Methods | pp.12-13 | 2026_Xie_Highly_Accurate_Estimation_of_the_Fold_Accuracy_of_p0025] 明确提到 “two global structural similarity metrics … including the TM-score … and Oligo-GDTTS”。
  - 来源：[来源5: 2024_Liang_Recent_advances_and_challenges_in_protein_complex_model.pdf | pp.2-2 | 2024_Liang_Recent_advances_and_challenges_in_protein_complex_model_p0005] 提到 “reference metrics Oligo-GDTTS and TM-score are used to evaluate the overall topology of complexes”。
  - 来源：[来源2: 2023_Kryshtafovych_New_prediction_categories_in_CASP15.pdf | 2.3.3 | EMA evaluation measures | pp.5-5 | 2023_Kryshtafovych_New_prediction_categories_in_CASP15_p0010] 指出 “oligomeric Template Modeling score (TM-score) for overall topology (SCORE) … an oligomeric GDT-like score, referred to as oligo-GDTTS”。

- **QSCORE（界面精度）**：常用 **QS-score** 和 **DockQ-wave**，用于评估复合物链间界面的准确性。
  - 来源：[来源4] 提到 “interface-specific metrics were used, including the QS-score … and DockQ-wave”。
  - 来源：[来源5] 提到 “QSCORE track uses reference metrics DockQ-wave and QS-score to assess the quality of the interface”。
  - 来源：[来源2] 提到 “contact based QS-score which is interface centric (QSCORE) … DockQ-wave”。

以上四个指标是 CASP16 及之前 CASP 中评估全局模型质量的主要参考指标（reference metrics）。此外，评估方法性能时还会使用 Pearson 相关系数、Spearman 相关系数、ROC AUC 和 Loss 等统计指标，但这些属于评价方法性能的统计指标而非直接衡量模型质量的指标。


**来源**:

- 1. 2026_Fadini_Highlights_of_Model_Quality_Assessment_in_CASP16.pdf | RESEARCH ARTICLE OPEN ACCESS > 1 | Introduction | pp.2-2 | 2026_Fadini_Highlights_of_Model_Quality_Assessment_in_CASP16_p0003 | [text] score=0.8219
- 2. 2023_Kryshtafovych_New_prediction_categories_in_CASP15.pdf | PROTEINS WILEY. > 2.3 | Estimation of model accuracy for oligomeric targets | pp.5-5 | 2023_Kryshtafovych_New_prediction_categories_in_CASP15_p0010 | [text] score=0.717
- 3. 2023_刘栋_蛋白质结构模型质量评估方法综述.pdf | 物 理 学 报   Acta  Phys.  Sin. Vol. 72, No. 24 (2023) 248702 | pp.5-5 | 2023_刘栋_蛋白质结构模型质量评估方法综述_p0014 | [text] score=0.7092
- 4. 2026_Xie_Highly_Accurate_Estimation_of_the_Fold_Accuracy_of.pdf | bioRxiv preprint doi: https://doi.org/10.64898/2026.04.15.718808; this version posted May 13, 2026. The copyright holder for this preprint (which was not certified by peer review) is the author/funder. All rights reserved. No reuse allowed without permission. > Performance Comparison of DeepUMQA-Global with the CASP16 EMA Methods | pp.12-13 | 2026_Xie_Highly_Accurate_Estimation_of_the_Fold_Accuracy_of_p0025 | [text] score=0.6262
- 5. 2024_Liang_Recent_advances_and_challenges_in_protein_complex_model.pdf | journal homepage: www.elsevier.com/locate/csbj | pp.2-2 | 2024_Liang_Recent_advances_and_challenges_in_protein_complex_model_p0005 | [text] score=0.4574
- 6. 2023_刘栋_蛋白质结构模型质量评估方法综述.pdf | 物 理 学 报   Acta  Phys.  Sin. Vol. 72, No. 24 (2023) 248702 > 2 国际蛋白质结构预测的关键评估竞赛 (CASP) 和全球连续自动模型评估竞赛 (CAMEO) | pp.3-3 | 2023_刘栋_蛋白质结构模型质量评估方法综述_p0007 | [text] score=0.3019

## 查询 2: DeepUMQA 和 DeepUMQA-X 的区别是什么？

**拒答**: False | **best_score**: 0.977 (rerank)


**回答**:

根据现有知识库，DeepUMQA 和 DeepUMQA-X 的主要区别如下：

1. **定位与范围**：DeepUMQA 是一个基础的单模型方法系列，用于蛋白模型质量评估。DeepUMQA-X 则是一个综合性的在线服务器，整合了多个单模型方法（包括从 DeepUMQA 系列扩展而来的 GraphCPLMQA2 以及 DeepUMQAS）与共识策略，为蛋白单链和复合物模型提供整体、界面和残基水平的全面质量评估。[来源2: 2.4.2–2.4.3 | doc_p0037]

2. **技术架构**：DeepUMQA-X 在 DeepUMQA 系列的基础上进行了显著增强。其单模型组件 GraphCPLMQA2 引入了蛋白质语言模型（如 ESM2）和 AlphaFold 的 Evoformer 的嵌入等进化特征，并将原有卷积网络改进为图耦合网络架构。[来源4: pp.2–2 | doc_p0004] 此外，DeepUMQA-X 还集成了轻量级界面比对策略，专门用于提高大型组装体结构对齐的效率。[来源2: 2.4.3 | doc_p0037]

3. **功能覆盖**：DeepUMQA-X 能够同时输出 TM-score、QS-score、lDDT 等多种质量指标，而 DeepUMQA（如 DeepUMQAS）主要针对全局 TM-score 进行预测。[来源2: 2.4.2 | doc_p0037; 来源4: p2 | doc_p0004]

4. **提交方式**：DeepUMQA-X 以免费网络服务器的形式提供（http://zhanglab-bioinf.com/DeepUMQA-X），支持用户上传多个模型并获取结果，而 DeepUMQA 系列最初为本地运行的方法。[来源5: Abstract | doc_p0001; 来源2: 2.4.5 | doc_p0037]

综上，DeepUMQA 是构建 DeepUMQA-X 的基础单模型技术，而 DeepUMQA-X 是在此基础上构建的更全面、高效且易于使用的综合评估平台。


**来源**:

- 1. 2025_Zhang_DeepUMQA_X_Comprehensive_and_insightful_estimation_of_model.pdf | Liu et al. | pp.7-7 | 2025_Zhang_DeepUMQA_X_Comprehensive_and_insightful_estimation_of_model_p0022 | [text] score=0.9769
- 2. 2026_Fadini_Highlights_of_Model_Quality_Assessment_in_CASP16.pdf | RESEARCH ARTICLE OPEN ACCESS > 2.4.2 | Single-Model Method for Global Accuracy Estimation | pp.10-11 | 2026_Fadini_Highlights_of_Model_Quality_Assessment_in_CASP16_p0037 | [text] score=0.9484
- 3. 2025_Zhang_DeepUMQA_X_Comprehensive_and_insightful_estimation_of_model.pdf | Liu et al. > Conclusions | pp.7-7 | 2025_Zhang_DeepUMQA_X_Comprehensive_and_insightful_estimation_of_model_p0023 | [text] score=0.9449
- 4. 2025_Zhang_DeepUMQA_X_Comprehensive_and_insightful_estimation_of_model.pdf | 20 O XFORD OPEN ACCESS ANNIVERSARY | pp.2-2 | 2025_Zhang_DeepUMQA_X_Comprehensive_and_insightful_estimation_of_model_p0004 | [text] score=0.9427
- 5. 2025_Zhang_DeepUMQA_X_Comprehensive_and_insightful_estimation_of_model.pdf | DeepUMQA-X: Comprehensive and insightful estimation of model accuracy for protein single-chain and complex | pp.1-1 | 2025_Zhang_DeepUMQA_X_Comprehensive_and_insightful_estimation_of_model_p0001 | [text] score=0.9389
- 6. 2025_Zhang_DeepUMQA_X_Comprehensive_and_insightful_estimation_of_model.pdf | Liu et al. | pp.3-3 | 2025_Zhang_DeepUMQA_X_Comprehensive_and_insightful_estimation_of_model_p0006 | [figure] score=0.9221

## 查询 3: 哪些方法属于 single-model QA，哪些属于 consensus QA？

**拒答**: False | **best_score**: 0.984 (rerank)


**回答**:

根据上下文，可以明确区分 single-model QA 和 consensus QA 方法，具体如下：

### Single-model QA 方法
这些方法只依赖单个结构模型，不利用其他模型的信息。上下文列举的方法包括：

- ProQ2、ProQ3、ProQ3D（[来源3: 2022_Liu_Improved_model_quality_assessment_using_sequence_and_structural.pdf | pp.2-3 | 2022_Liu_Improved_model_quality_assessment_using_sequence_and_structural_p0002]）
- Ornate（[来源3: 同上]）
- GraphQA（[来源3: 同上]）
- DeepAccNet（[来源3: 同上]）
- DeepUMQA（[来源3: 同上]）
- GNN-DOVE、DProQA、ComplexQA、GraphGPSM（[来源4: 2024_Han_TopoQA_a_topological_deep_learning_based_approach_for.pdf | pp.2-2 | 2024_Han_TopoQA_a_topological_deep_learning_based_approach_for_p0003]）
- ProQRosCen、ProQRosFA、ProQ3（[来源5: 2016_Uziela_ProQ3_Improved_model_quality_assessments_using_Rosetta_energy.pdf | pp.2-2 | 2016_Uziela_ProQ3_Improved_model_quality_assessments_using_Rosetta_energy_p0004]）

此外，[来源3] 还指出 single-model QA 方法在 CASP14 中占比超过 70%，包括 ProQ 系列、Ornate、GraphQA、DeepAccNet、DeepUMQA 等。

### Consensus QA 方法
这些方法利用候选模型池中其他模型的信息来评估质量。上下文列举的方法包括：

- Pcons、APOLLO、ModFOLDclust、QDistance（[来源3: 同上，p.2]）
- Modfoldclust2（[来源6: 2016_Cao_DeepQA_improving_the_estimation_of_single_protein_model.pdf | pp.1-1 | 2016_Cao_DeepQA_improving_the_estimation_of_single_protein_model_p0005]）

[来源1] 也概括性指出 consensus 方法使用其他模型的信息，[来源6] 进一步说明其典型做法是计算模型与其他模型的平均结构相似度。

### 补充说明：quasi-single-model 方法
上下文还提到一类 quasi-single-model（或伪单模型）方法，它们只输入单个模型，但内部生成参考模型池进行比较，例如 MQAPsingle、ModFOLD8（[来源3: 同上，p.2]）和 StrMQA（[来源2: 2026_Fadini_Highlights_of_Model_Quality_Assessment_in_CASP16.pdf | pp.3-4 | 2026_Fadini_Highlights_of_Model_Quality_Assessment_in_CASP16_p0006]）。这类方法既不属于纯 single-model 也不属于纯 consensus，但通常被归为 quasi-single-model。严格按问题区分时，它们不被列入上述两类。


**来源**:

- 1. 2021_Guo_DeepUMQA_ultrafast_shape_recognition_based_protein_model_quality.pdf | DeepUMQA: ultrafast shape recognition-based protein model quality assessment using deep learning > 1 Introduction | pp.1-1 | 2021_Guo_DeepUMQA_ultrafast_shape_recognition_based_protein_model_quality_p0003 | [text] score=0.9841
- 2. 2026_Fadini_Highlights_of_Model_Quality_Assessment_in_CASP16.pdf | RESEARCH ARTICLE OPEN ACCESS > 2 | Results | pp.3-4 | 2026_Fadini_Highlights_of_Model_Quality_Assessment_in_CASP16_p0006 | [text] score=0.9817
- 3. 2022_Liu_Improved_model_quality_assessment_using_sequence_and_structural.pdf | bioRxiv preprint doi: https://doi.org/10.1101/2022.08.12.503819; this version posted August 15, 2022. The copyright holder for this preprint (which was not certified by peer review) is the author/funder. All rights reserved. No reuse allowed without permission. | pp.2-3 | 2022_Liu_Improved_model_quality_assessment_using_sequence_and_structural_p0002 | [text] score=0.9757
- 4. 2024_Han_TopoQA_a_topological_deep_learning_based_approach_for.pdf | https://doi.org/10.1093/bib/bbaf083 Problem Solving Protocol | pp.2-2 | 2024_Han_TopoQA_a_topological_deep_learning_based_approach_for_p0003 | [text] score=0.9734
- 5. 2016_Uziela_ProQ3_Improved_model_quality_assessments_using_Rosetta_energy.pdf | www.nature.com/scientificreports | pp.2-2 | 2016_Uziela_ProQ3_Improved_model_quality_assessments_using_Rosetta_energy_p0004 | [text] score=0.972
- 6. 2016_Cao_DeepQA_improving_the_estimation_of_single_protein_model.pdf | DeepQA: improving the estimation of single protein model quality with deep belief networks > Background | pp.1-1 | 2016_Cao_DeepQA_improving_the_estimation_of_single_protein_model_p0005 | [text] score=0.9581

## 查询 4: DockQ、QS-score 和 TM-score 分别适合评价什么对象？

**拒答**: False | **best_score**: 0.843 (rerank)


**回答**:

- **DockQ**：适合评价**蛋白质-蛋白质界面的准确性**，严格处理**单个界面**（single interfaces）。对于多链复合物，可使用其变体 DockQ-wave 进行全局加权评分。[来源1: 2023_Studer_Assessment_of_the_assessment_All_about_complexes.pdf | Methods for assessing global structure accuracy estimation | pp.2-2 | 2023_Studer_Assessment_of_the_assessment_All_about_complexes_p0004]; [来源4: 2024_Han_TopoQA_a_topological_deep_learning_based_approach_for.pdf | Evaluation using different reference metrics | pp.9-9 | 2024_Han_TopoQA_a_topological_deep_learning_based_approach_for_p0039]

- **QS-score**：适合评价**整个复合物的界面相似性**，通过共享界面接触（contacts）量化，能够一次性比较**全复合物**（full complexes），并天然支持高阶多聚体。[来源1: 同上]; [来源5: 2024_Waterhouse_The_structure_assessment_web_server_for_proteins_complexes.pdf | Comparison to reference | pp.4-4 | 2024_Waterhouse_The_structure_assessment_web_server_for_proteins_complexes_p0013]

- **TM-score**：适合评价**蛋白质结构（包括单体、复合物甚至 RNA）的拓扑相似性**（topological similarity），是一种全局结构相似性度量，与大小无关，使用序列无关的比对（如 US-align）。[来源1: 同上]; [来源5: 同上]


**来源**:

- 1. 2023_Studer_Assessment_of_the_assessment_All_about_complexes.pdf | DOI: 10.1002/prot.26612 > 2.2 | Methods for assessing global structure accuracy estimation | pp.2-2 | 2023_Studer_Assessment_of_the_assessment_All_about_complexes_p0004 | [text] score=0.8433
- 2. 2024_Han_TopoQA_a_topological_deep_learning_based_approach_for.pdf | Han et al. > Reference metrics | pp.3-3 | 2024_Han_TopoQA_a_topological_deep_learning_based_approach_for_p0006 | [text] score=0.8124
- 3. 2025_Studer_A_fully_automated_benchmarking_suite_to_compare_macromolecular.pdf | https://doi.org/10.1038/s41592-025-02973-z | pp.7-7 | 2025_Studer_A_fully_automated_benchmarking_suite_to_compare_macromolecular_p0019 | [text] score=0.7795
- 4. 2024_Han_TopoQA_a_topological_deep_learning_based_approach_for.pdf | Han et al. > Evaluation using different reference metrics | pp.9-9 | 2024_Han_TopoQA_a_topological_deep_learning_based_approach_for_p0039 | [text] score=0.756
- 5. 2024_Waterhouse_The_structure_assessment_web_server_for_proteins_complexes.pdf | Nucleic Acids Research, 2024, Vol. 52, Web Server issue > Comparison to reference | pp.4-4 | 2024_Waterhouse_The_structure_assessment_web_server_for_proteins_complexes_p0013 | [text] score=0.7272
- 6. 2025_Hou_High_accuracy_protein_complex_structure_modeling_based_on.pdf | https://doi.org/10.1038/s41467-025-65090-7 | pp.6-7 | 2025_Hou_High_accuracy_protein_complex_structure_modeling_based_on_p0014 | [text] score=0.7233

## 查询 5: 如果知识库没有证据，系统应该如何回答？这104篇里哪篇证明了MViewEMA能评估蛋白-配体复合物？

**拒答**: False | **best_score**: 0.400 (rerank)


**回答**:

根据铁律第2条，当上下文不足以回答问题时，必须明确回答：“当前知识库中没有足够证据回答该问题。”

关于您问的“这104篇里哪篇证明了MViewEMA能评估蛋白-配体复合物”，当前提供的上下文仅包含两份文档（2026_Liang_TriGraphQA...和2023_刘栋_蛋白质结构模型质量评估方法综述.pdf），并未提及“104篇”这一数量。此外，上下文中的MViewEMA仅在蛋白-蛋白复合物（如二聚体、多聚体）上进行了评估（来源1 pp.11-12；来源2 pp.14-16；来源3 pp.12-13），均未明确涉及“蛋白-配体（小分子配体）复合物”的评估。因此，当前知识库中没有足够证据回答该问题。


**来源**:

- 1. 2026_Liang_TriGraphQA_a_triple_graph_learning_framework_for_model.pdf | bioRxiv preprint doi: https://doi.org/10.64898/2026.03.17.712533; this version posted March 20, 2026. The copyright holder for this preprint (which was not certified by peer review) is the author/funder, who has granted bioRxiv a license to display the preprint in perpetuity. It is made available under a CC-BY 4.0 International license. > Performance Evaluation on the Dimer50 Dataset | pp.11-12 | 2026_Liang_TriGraphQA_a_triple_graph_learning_framework_for_model_p0008 | [text] score=0.3995
- 2. 2026_Liang_TriGraphQA_a_triple_graph_learning_framework_for_model.pdf | bioRxiv preprint doi: https://doi.org/10.64898/2026.03.17.712533; this version posted March 20, 2026. The copyright holder for this preprint (which was not certified by peer review) is the author/funder, who has granted bioRxiv a license to display the preprint in perpetuity. It is made available under a CC-BY 4.0 International license. | pp.14-16 | 2026_Liang_TriGraphQA_a_triple_graph_learning_framework_for_model_p0025 | [text] score=0.264
- 3. 2026_Liang_TriGraphQA_a_triple_graph_learning_framework_for_model.pdf | bioRxiv preprint doi: https://doi.org/10.64898/2026.03.17.712533; this version posted March 20, 2026. The copyright holder for this preprint (which was not certified by peer review) is the author/funder, who has granted bioRxiv a license to display the preprint in perpetuity. It is made available under a CC-BY 4.0 International license. | pp.12-13 | 2026_Liang_TriGraphQA_a_triple_graph_learning_framework_for_model_p0017 | [text] score=0.2328
- 4. 2026_Liang_TriGraphQA_a_triple_graph_learning_framework_for_model.pdf | bioRxiv preprint doi: https://doi.org/10.64898/2026.03.17.712533; this version posted March 20, 2026. The copyright holder for this preprint (which was not certified by peer review) is the author/funder, who has granted bioRxiv a license to display the preprint in perpetuity. It is made available under a CC-BY 4.0 International license. | pp.17-17 | 2026_Liang_TriGraphQA_a_triple_graph_learning_framework_for_model_p0032 | [figure] score=0.1176
- 5. 2023_刘栋_蛋白质结构模型质量评估方法综述.pdf | 物 理 学 报   Acta  Phys.  Sin. Vol. 72, No. 24 (2023) 248702 > 5 模型质量评估方法的挑战与发展趋势 | pp.13-14 | 2023_刘栋_蛋白质结构模型质量评估方法综述_p0037 | [text] score=0.0361
- 6. 2023_刘栋_蛋白质结构模型质量评估方法综述.pdf | 物 理 学 报   Acta  Phys.  Sin. Vol. 72, No. 24 (2023) 248702 | pp.11-11 | 2023_刘栋_蛋白质结构模型质量评估方法综述_p0029 | [text] score=0.017