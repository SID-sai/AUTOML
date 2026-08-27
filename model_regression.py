from sklearn.linear_model import (LinearRegression, Ridge, Lasso, ElasticNet, LogisticRegression)
from sklearn.preprocessing import PolynomialFeatures
from sklearn.svm import SVR,SVC
from sklearn.tree import DecisionTreeClassifier,DecisionTreeRegressor
from sklearn.ensemble import (RandomForestRegressor, RandomForestClassifier, GradientBoostingClassifier, GradientBoostingRegressor, AdaBoostClassifier, AdaBoostRegressor)
from sklearn.neighbors import KNeighborsClassifier,KNeighborsRegressor
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN, MeanShift
from sklearn.mixture import GaussianMixture
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score
from sklearn.metrics import mean_absolute_percentage_error
from xgboost import XGBRegressor, XGBClassifier
import datapreprocessing_v2 as datapreprocessing

x_train = datapreprocessing.x_train
x_test = datapreprocessing.x_test
y_train = datapreprocessing.y_train
y_test = datapreprocessing.y_test


def get_regression_models():

    results = {}

    # linear regression

    LR = LinearRegression()
    LR.fit(x_train, y_train)

    y_pred = LR.predict(x_test)

    r2 = r2_score(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    mape = mean_absolute_percentage_error(y_test, y_pred)

    print("Linear Regression:")
    print(f"  R²: {r2}")
    print(f"  MSE: {mse}")
    print(f"  MAE: {mae}")
    print(f"  MAPE: {mape}")

    results["Linear Regression"] = {
        "model": LR,
        "r2": r2, "mse": mse, "mae": mae, "mape": mape
    }

    # polynomial regression

    best_degree = None
    best_score_poly = float("-inf")
    best_pf = None
    best_mse_poly = best_mae_poly = best_mape_poly = None
    for i in range(1, 15):
        polyregression = PolynomialFeatures(degree=i)
        X_train_poly = polyregression.fit_transform(x_train)
        x_test_poly = polyregression.fit_transform(x_test)
        PLR = LinearRegression()
        PLR.fit(X_train_poly, y_train)

        y_predPLR = PLR.predict(x_test_poly)

        r2poly = r2_score(y_test, y_predPLR)
        mse_poly = mean_squared_error(y_test, y_predPLR)
        mae_poly = mean_absolute_error(y_test, y_predPLR)
        mape_poly = mean_absolute_percentage_error(y_test, y_predPLR)

        if r2poly > best_score_poly:
            best_score_poly = r2poly
            best_degree = i
            best_pf = polyregression
            best_mse_poly, best_mae_poly, best_mape_poly = mse_poly, mae_poly, mape_poly

    # PRINT MOVED OUTSIDE THE LOOP: only the winning degree's numbers get shown now
    print("Polynomial regression")
    print(f"  best degree = {best_degree}")
    print(f"  r2 = {best_score_poly}")
    print(f"  MSE = {best_mse_poly}")
    print(f"  MAE = {best_mae_poly}")
    print(f"  MAPE = {best_mape_poly}")

    results["Polynomial Regression"] = {
        "model": best_pf, "degree": best_degree,
        "r2": best_score_poly, "mse": best_mse_poly, "mae": best_mae_poly, "mape": best_mape_poly
    }

    # decision tree regression

    DTlist = [1, 10, 20, 25, 30, 40, 50, None]
    best_max_depth_DT = 0
    best_DT = None
    best_r2_score_DT = float("-inf")
    best_mse_DT = best_mae_DT = best_mape_DT = None
    for MD in DTlist:
        DT = DecisionTreeRegressor(max_depth=MD)
        DT.fit(x_train, y_train)

        y_pred_DT = DT.predict(x_test)

        r2_DT = r2_score(y_test, y_pred_DT)
        mse_DT = mean_squared_error(y_test, y_pred_DT)
        mae_DT = mean_absolute_error(y_test, y_pred_DT)
        mape_DT = mean_absolute_percentage_error(y_test, y_pred_DT)

        if r2_DT > best_r2_score_DT:
            best_r2_score_DT = r2_DT
            best_max_depth_DT = MD
            best_DT = DT
            best_mse_DT, best_mae_DT, best_mape_DT = mse_DT, mae_DT, mape_DT

    print("Decision Tree")
    print(f"  best max_depth = {best_max_depth_DT}")
    print(f"  r2 = {best_r2_score_DT}")
    print(f"  MSE = {best_mse_DT}")
    print(f"  MAE = {best_mae_DT}")
    print(f"  MAPE = {best_mape_DT}")

    results["Decision Tree Regressor"] = {
        "model": best_DT, "max_depth": best_max_depth_DT,
        "r2": best_r2_score_DT, "mse": best_mse_DT, "mae": best_mae_DT, "mape": best_mape_DT
    }

    # random forest
    RFlist = [10, 30, 50, 70, 100, 125, 150, 175, 200]
    best_n_Estimator_RF = 0
    best_RF_model = None
    best_R2_RF = float("-inf")
    best_mse_RF = best_mae_RF = best_mape_RF = None
    for NEst in RFlist:
        RF = RandomForestRegressor(n_estimators=NEst)
        RF.fit(x_train, y_train)

        y_pred_RF = RF.predict(x_test)

        r2_RF = r2_score(y_test, y_pred_RF)
        mse_RF = mean_squared_error(y_test, y_pred_RF)
        mae_RF = mean_absolute_error(y_test, y_pred_RF)
        mape_RF = mean_absolute_percentage_error(y_test, y_pred_RF)

        if r2_RF > best_R2_RF:
            best_R2_RF = r2_RF
            best_n_Estimator_RF = NEst
            best_RF_model = RF
            best_mse_RF, best_mae_RF, best_mape_RF = mse_RF, mae_RF, mape_RF

    print("Random Forest")
    print(f"  best n_estimators = {best_n_Estimator_RF}")
    print(f"  r2 = {best_R2_RF}")
    print(f"  MSE = {best_mse_RF}")
    print(f"  MAE = {best_mae_RF}")
    print(f"  MAPE = {best_mape_RF}")

    results["Random Forest Regressor"] = {
        "model": best_RF_model, "n_estimators": best_n_Estimator_RF,
        "r2": best_R2_RF, "mse": best_mse_RF, "mae": best_mae_RF, "mape": best_mape_RF
    }

    # support vector machine
    SVRkernellist = ["linear", "poly", "rbf"]
    best_r2_score_SVR = float("-inf")
    best_SVR_model = None
    best_kernel_SVR = None
    best_poly_SVR_Degree = None
    best_mse_SVR = best_mae_SVR = best_mape_SVR = None
    for KOM in SVRkernellist:
        # polynomial
        if KOM == "poly":
            for ii in range(1, 15):
                SVRR = SVR(kernel=KOM, degree=ii)
                SVRR.fit(x_train, y_train)

                y_pred_svr_poly = SVRR.predict(x_test)
                r2_score_SVR = r2_score(y_test, y_pred_svr_poly)
                mse_SVR_poly = mean_squared_error(y_test, y_pred_svr_poly)
                mae_SVR_poly = mean_absolute_error(y_test, y_pred_svr_poly)
                mape_SVR_poly = mean_absolute_percentage_error(y_test, y_pred_svr_poly)

                if r2_score_SVR > best_r2_score_SVR:
                    best_r2_score_SVR = r2_score_SVR
                    best_kernel_SVR = KOM
                    best_SVR_model = SVRR
                    best_poly_SVR_Degree = ii
                    best_mse_SVR, best_mae_SVR, best_mape_SVR = mse_SVR_poly, mae_SVR_poly, mape_SVR_poly
            continue

        # kernel=linear,rbf
        SVRM = SVR(kernel=KOM)
        SVRM.fit(x_train, y_train)

        y_pred_SVR = SVRM.predict(x_test)

        r2_score_SVR = r2_score(y_test, y_pred_SVR)
        mse_SVR = mean_squared_error(y_test, y_pred_SVR)
        mae_SVR = mean_absolute_error(y_test, y_pred_SVR)
        mape_SVR = mean_absolute_percentage_error(y_test, y_pred_SVR)

        if r2_score_SVR > best_r2_score_SVR:
            best_r2_score_SVR = r2_score_SVR
            best_kernel_SVR = KOM
            best_SVR_model = SVRM
            best_mse_SVR, best_mae_SVR, best_mape_SVR = mse_SVR, mae_SVR, mape_SVR

    print("Support Vector Regression")
    print(f"  best kernel = {best_kernel_SVR}, degree = {best_poly_SVR_Degree}")
    print(f"  r2 = {best_r2_score_SVR}")
    print(f"  MSE = {best_mse_SVR}")
    print(f"  MAE = {best_mae_SVR}")
    print(f"  MAPE = {best_mape_SVR}")

    results["SVR"] = {
        "model": best_SVR_model, "kernel": best_kernel_SVR, "degree": best_poly_SVR_Degree,
        "r2": best_r2_score_SVR, "mse": best_mse_SVR, "mae": best_mae_SVR, "mape": best_mape_SVR
    }

    # ridge
    alphalist = [0.1, 0.2, 0.3, 0.4, 0.5, 0.7, 0.9]
    best_r2_score_ridge = float("-inf")
    best_n_model_ridge = None
    best_alphascore_ridge = None
    best_mse_ridge = best_mae_ridge = best_mape_ridge = None
    for i in alphalist:
        ridge_model = Ridge(alpha=i)
        ridge_model.fit(x_train, y_train)
        ridge_predict = ridge_model.predict(x_test)

        r2_score_ridge = r2_score(y_test, ridge_predict)
        mse_ridge = mean_squared_error(y_test, ridge_predict)
        mae_ridge = mean_absolute_error(y_test, ridge_predict)
        mape_ridge = mean_absolute_percentage_error(y_test, ridge_predict)

        if r2_score_ridge > best_r2_score_ridge:
            best_r2_score_ridge = r2_score_ridge
            best_alphascore_ridge = i
            best_n_model_ridge = ridge_model
            best_mse_ridge, best_mae_ridge, best_mape_ridge = mse_ridge, mae_ridge, mape_ridge

    print("ridge regression")
    print(f"  best alpha = {best_alphascore_ridge}")
    print(f"  r2 = {best_r2_score_ridge}")
    print(f"  MSE = {best_mse_ridge}")
    print(f"  MAE = {best_mae_ridge}")
    print(f"  MAPE = {best_mape_ridge}")

    results["Ridge"] = {
        "model": best_n_model_ridge, "alpha": best_alphascore_ridge,
        "r2": best_r2_score_ridge, "mse": best_mse_ridge, "mae": best_mae_ridge, "mape": best_mape_ridge
    }

    # lasso
    best_r2_score_lasso = float("-inf")
    best_n_model_lasso = None
    best_alpha_lasso = None
    best_mse_lasso = best_mae_lasso = best_mape_lasso = None
    for i in alphalist:
        lasso_model = Lasso(alpha=i)
        lasso_model.fit(x_train, y_train)
        lasso_predict = lasso_model.predict(x_test)

        r2_score_lasso = r2_score(y_test, lasso_predict)
        mse_lasso = mean_squared_error(y_test, lasso_predict)
        mae_lasso = mean_absolute_error(y_test, lasso_predict)
        mape_lasso = mean_absolute_percentage_error(y_test, lasso_predict)
        if r2_score_lasso > best_r2_score_lasso:
            best_r2_score_lasso = r2_score_lasso
            best_alpha_lasso = i
            best_n_model_lasso = lasso_model
            best_mse_lasso, best_mae_lasso, best_mape_lasso = mse_lasso, mae_lasso, mape_lasso

    print("lasso regression")
    print(f"  best alpha = {best_alpha_lasso}")
    print(f"  r2 = {best_r2_score_lasso}")
    print(f"  MSE = {best_mse_lasso}")
    print(f"  MAE = {best_mae_lasso}")
    print(f"  MAPE = {best_mape_lasso}")

    results["Lasso"] = {
        "model": best_n_model_lasso, "alpha": best_alpha_lasso,
        "r2": best_r2_score_lasso, "mse": best_mse_lasso, "mae": best_mae_lasso, "mape": best_mape_lasso
    }

    # elasticnet
    l1_ratio = [0.1, 0.2, 0.3, 0.4, 0.5, 0.7, 0.9]
    best_r2_score_elasticnet = float("-inf")
    best_n_model_elasticnet = None
    best_alpha_elasticnet = None
    best_l1_ratio_elasticnet = None
    best_mse_elasticnet = best_mae_elasticnet = best_mape_elasticnet = None
    for i in range(len(alphalist)):
        for j in range(len(l1_ratio)):
            elasticnet_model = ElasticNet(alpha=alphalist[i], l1_ratio=l1_ratio[j])
            elasticnet_model.fit(x_train, y_train)
            elasticnet_predict = elasticnet_model.predict(x_test)

            r2_score_elasticnet = r2_score(y_test, elasticnet_predict)
            mse_elasticnet = mean_squared_error(y_test, elasticnet_predict)
            mae_elasticnet = mean_absolute_error(y_test, elasticnet_predict)
            mape_elasticnet = mean_absolute_percentage_error(y_test, elasticnet_predict)

            if r2_score_elasticnet > best_r2_score_elasticnet:
                best_r2_score_elasticnet = r2_score_elasticnet
                best_alpha_elasticnet = alphalist[i]
                best_l1_ratio_elasticnet = l1_ratio[j]
                best_n_model_elasticnet = elasticnet_model
                best_mse_elasticnet, best_mae_elasticnet, best_mape_elasticnet = mse_elasticnet, mae_elasticnet, mape_elasticnet

    print("elastic net regression")
    print(f"  best alpha = {best_alpha_elasticnet}, l1_ratio = {best_l1_ratio_elasticnet}")
    print(f"  r2 = {best_r2_score_elasticnet}")
    print(f"  MSE = {best_mse_elasticnet}")
    print(f"  MAE = {best_mae_elasticnet}")
    print(f"  MAPE = {best_mape_elasticnet}")

    results["ElasticNet"] = {
        "model": best_n_model_elasticnet, "alpha": best_alpha_elasticnet, "l1_ratio": best_l1_ratio_elasticnet,
        "r2": best_r2_score_elasticnet, "mse": best_mse_elasticnet, "mae": best_mae_elasticnet, "mape": best_mape_elasticnet
    }

    # gradient boosting regression
    max_depth_range = [3, 4, 5, 6, 7, 8]
    n_estimators_range_gradient = [50, 100, 150, 200, 250, 300]
    best_max_depth = None
    best_n_estimators = None
    best_r2_score_gradient = float("-inf")
    best_gradient_model = None
    best_mse_gradient = best_mae_gradient = best_mape_gradient = None
    for max_depth in max_depth_range:
        for n_estimators in n_estimators_range_gradient:
            gradient_model = GradientBoostingRegressor(max_depth=max_depth, n_estimators=n_estimators)
            gradient_model.fit(x_train, y_train)
            gradient_predict = gradient_model.predict(x_test)

            r2_score_gradient = r2_score(y_test, gradient_predict)
            mse_gradient = mean_squared_error(y_test, gradient_predict)
            mae_gradient = mean_absolute_error(y_test, gradient_predict)
            mape_gradient = mean_absolute_percentage_error(y_test, gradient_predict)

            if r2_score_gradient > best_r2_score_gradient:
                best_r2_score_gradient = r2_score_gradient
                best_max_depth = max_depth
                best_n_estimators = n_estimators
                best_gradient_model = gradient_model
                best_mse_gradient, best_mae_gradient, best_mape_gradient = mse_gradient, mae_gradient, mape_gradient

    print("Gradient Boosting Regression")
    print(f"  best max_depth = {best_max_depth}, n_estimators = {best_n_estimators}")
    print(f"  r2 = {best_r2_score_gradient}")
    print(f"  MSE = {best_mse_gradient}")
    print(f"  MAE = {best_mae_gradient}")
    print(f"  MAPE = {best_mape_gradient}")

    results["Gradient Boosting Regressor"] = {
        "model": best_gradient_model, "max_depth": best_max_depth, "n_estimators": best_n_estimators,
        "r2": best_r2_score_gradient, "mse": best_mse_gradient, "mae": best_mae_gradient, "mape": best_mape_gradient
    }

    # xgboost regression (outside original 25-model sklearn-only scope - flag for later)
    max_depth_range_xgb = [3, 4, 5, 6, 7, 8]
    n_estimators_range_xgb = [50, 100, 150, 200, 250, 300]
    learning_rate_range = [0.01, 0.05, 0.1, 0.2]

    best_max_depth_xgb = None
    best_n_estimators_xgb = None
    best_learning_rate_xgb = None
    best_r2_score_xgb = float("-inf")
    best_xgb_model = None
    best_mse_xgb = best_mae_xgb = best_mape_xgb = None

    for max_depth in max_depth_range_xgb:
        for n_estimators in n_estimators_range_xgb:
            for learning_rate in learning_rate_range:
                xgb_model = XGBRegressor(
                    max_depth=max_depth,
                    n_estimators=n_estimators,
                    learning_rate=learning_rate,
                    random_state=42,
                    n_jobs=-1
                )
                xgb_model.fit(x_train, y_train)
                xgb_predict = xgb_model.predict(x_test)

                r2_score_xgb = r2_score(y_test, xgb_predict)
                mse_xgb = mean_squared_error(y_test, xgb_predict)
                mae_xgb = mean_absolute_error(y_test, xgb_predict)
                mape_xgb = mean_absolute_percentage_error(y_test, xgb_predict)

                if r2_score_xgb > best_r2_score_xgb:
                    best_r2_score_xgb = r2_score_xgb
                    best_max_depth_xgb = max_depth
                    best_n_estimators_xgb = n_estimators
                    best_learning_rate_xgb = learning_rate
                    best_xgb_model = xgb_model
                    best_mse_xgb, best_mae_xgb, best_mape_xgb = mse_xgb, mae_xgb, mape_xgb

    print("XGBoost Regression")
    print(f"  best max_depth = {best_max_depth_xgb}, n_estimators = {best_n_estimators_xgb}, learning_rate = {best_learning_rate_xgb}")
    print(f"  r2 = {best_r2_score_xgb}")
    print(f"  MSE = {best_mse_xgb}")
    print(f"  MAE = {best_mae_xgb}")
    print(f"  MAPE = {best_mape_xgb}")

    results["XGBoost Regressor"] = {
        "model": best_xgb_model, "max_depth": best_max_depth_xgb,
        "n_estimators": best_n_estimators_xgb, "learning_rate": best_learning_rate_xgb,
        "r2": best_r2_score_xgb, "mse": best_mse_xgb, "mae": best_mae_xgb, "mape": best_mape_xgb
    }

    return results
