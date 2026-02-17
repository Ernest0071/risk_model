# Risk Control Model (risk_model) Automated Modeling Code

Due to various reasons and frequent job changes, it has been difficult to return to a large company to work on risk control models. Therefore, I'm making the code I've accumulated over the years public. If it can be beneficial to someone and help improve risk management, it would be a comfort. I really enjoy working on risk control haha. Of course, there may be some bugs that I'll fix and add to when I have the time.

In theory, this set of code can achieve automated variable processing, binning, model training, and scoring for scorecards.

If you find any bugs or have usage issues, feel free to email me at: fengyuguohou2010@hotmail.com.

# Table of Contents:

1. Non-traditional derivative data processing, including missing value handling, label_encode, discrete value WOE assignment, y-based TF-IDF, variable derivation based on four unsupervised clustering methods (kmeans, pca, tsne, nmf), and GBDT-based variable derivation (RNN-based derivation will be added later when time permits). Located in data_transform.py file.

2. Automatic WOE optimal binning (monotonic or unimodal and satisfying IV conditions), close to SAS-EM effect, minimal manual intervention required. bin_new.py

3. Variable selection: based on PSI, correlation, IV, KS, and variable clustering. auswahlen.py

4. Factor analysis: Unsupervised factor analysis. factor_analysis.py

5. Sample distribution alignment, can perform transfer learning on similar samples, recall samples closer to new business small samples from large samples for learning. distribution_adjust.py

6. Modeling code, including stepwise and Monte Carlo variable selection logistic regression, LGBM, RNN. Also includes machine learning variable interpretability code based on SHAP and binning comparison. build_model.py

7. Scorecard scoring code. score.py

# Usage Guide:

# 1 data_transform.py 
Contains one main class: feature_eng

ceshi=feature_eng(col1,col2,y, Data,Test_data)

col1: list of numeric variables

col2: list of discrete variables

y: label

Data: training set

Test_data: test set

dir(feature_eng) to view methods 

drop_missing: handles missing values

gbdt_e: generates GBDT derived variables

label_encode: generates label_encode variables

woe_encode: uses WOE to assign values to discrete variables

y_tf_idf: y-based TF-IDF derivation

uns: generates four types of unsupervised derivations (see: https://github.com/maidoudoujiushiwo/Unsupervised)

![image](https://github.com/maidoudoujiushiwo/risk_model/blob/master/image/tsne.png)

As you can see from the plot markers based on german_credit data, although it's an unsupervised result, it has strong discriminative ability for y's 0 and 1, which fits well. There may be some element of luck.

# 2 bin_new.py

This is code for automatic binning with almost no manual adjustment required, just call the class: ff_bin_woe.

Input parameters:
y: label

data: input training set

data1: can input test set simultaneously, if no test set use pd.DataFrame()

piece: expected maximum number of bins

rate: minimum expected proportion of samples in each bin

min_size: minimum number of samples in each bin

out_in_list: special values, separate bin

not_var_list: variables that don't need binning
flag_list=[y]: stores label

ks: whether to use KS or IV for initial coarse binning, True for KS, False for IV (only these two options)

ur: whether to have unimodal or all variables monotonic in binning. Can only choose True or False.

Example: 

ceshi=ff_bin_woe('y',factor0[col+['y']], pd.DataFrame(), 5, 0.05, 50, [], [], ['y'],True,False)

ceshi.woe()

In the generated results: ceshi.iv stores IV results, ceshi.d0 stores binned dataset, ceshi.messa (important, also needed for subsequent scoring file generation) stores binning rules.

If a new test set data arrives, just call: dd=ceshi.dwoe(Data.copy())

This completes the WOE transformation on the new test set.

Note: ks=False uses IV for coarse binning, which may achieve higher final IV bins, but binning speed will be slightly slower than KS coarse binning.

# 3 auswahlen.py

The auswahle class mainly implements three functions:

1. PSI calculation

2. Based on correlation and univariate KS, remove the one with lower KS from two highly correlated variables

3. varclust variable cluster analysis, similar to proc varclus in SAS

# 4 factor_analysis.py

Implements unsupervised factor analysis, can be combined with business experience to pre-judge dimensions and derivation logic, suitable for some simple unsupervised scoring scenarios.

Example:

ad=factor_analysis(Data,col,5)

data: training set, col: variable list, 5: specified number of factors

ad.test()

Tests whether factor analysis can be performed, significance.

ad.analysis()

Run results

ad._plot()

Plot


Results for german_credit data are shown below:
![image](https://github.com/maidoudoujiushiwo/risk_model/blob/master/image/fa0.png)
![image](https://github.com/maidoudoujiushiwo/risk_model/blob/master/image/fa1.png)

# 5 build_model.py

stepwise and MonteCarlo are two scorecard models based on logistic regression in statsmodels, specific scoring requires calling score.py.

model_lgbm is a simple LGBM model training kernel, needs grid-search added.

MyRNN is a simple RNN model example. Planning to add loan data, embed categories, concat transaction data, and create an RNN B-card. Will continue trying this at future opportunities.

shap_woe_explain is used to explain whether variables in machine learning models are reasonable. If WOE and SHAP show opposite trends, it indicates that although the variable appears to enter the model, it's not playing its proper role.

Two situations shown in the figures:

![image](https://github.com/maidoudoujiushiwo/risk_model/blob/master/image/微信图片_20200804221500.jpg)
![image](https://github.com/maidoudoujiushiwo/risk_model/blob/master/image/微信图片_20200804221506.jpg)

# 6 distribution_adjust.py

For this section, you can refer to my previous article: https://mp.weixin.qq.com/s/722dDYdKf2sMqP8wGwVvZA. Using CGAN (supervised adversarial network) to select modeling samples.

You can also simply use LGBM with predefined labels for this, which is a function to recall data similar to new business samples from large sample data.


# 7 score.py

This section is code for scoring based on odds, PDO baseline, and doubling scores, relatively procedural.

Input parameters for score class:

model: logit = sm.Logit(m1[y],m1[col+['1']]) model = logit.fit() is the fitted result

col: variables entering the model

messa: WOE binning information generated by ff_bin_woe in code section 2, which is the messa information in the class

base: baseline such as 600

odd: odds ratio such as 20

pdo: PDO



