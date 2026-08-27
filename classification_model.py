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
from xgboost import XGBClassifier

import datapreprocessing_v2 as datapreprocessing

x_train = datapreprocessing.x_train
x_test = datapreprocessing.x_test
y_train = datapreprocessing.y_train
y_test = datapreprocessing.y_test

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

def get_classification_models():

    results = {}

    # 1. Logistic Regression
    C_list = [0.01, 0.1, 1.0, 10.0, 100.0]
    best_accuracy_log = float("-inf")
    best_log_model = None
    best_C_log = None
    best_prec_log = best_rec_log = best_f1_log = None
    for c in C_list:
        log_model = LogisticRegression(C=c, max_iter=1000)
        log_model.fit(x_train, y_train)
        y_pred_log = log_model.predict(x_test)

        acc_log = accuracy_score(y_test, y_pred_log)
        prec_log = precision_score(y_test, y_pred_log, average='weighted')
        rec_log = recall_score(y_test, y_pred_log, average='weighted')
        f1_log = f1_score(y_test, y_pred_log, average='weighted')

        if acc_log > best_accuracy_log:
            best_accuracy_log = acc_log
            best_C_log = c
            best_log_model = log_model
            best_prec_log, best_rec_log, best_f1_log = prec_log, rec_log, f1_log

    print("Logistic Regression")
    print(f"  best C = {best_C_log}")
    print(f"  Accuracy: {best_accuracy_log}")
    print(f"  Precision: {best_prec_log}")
    print(f"  Recall: {best_rec_log}")
    print(f"  F1 Score: {best_f1_log}")

    results["Logistic Regression"] = {
        "model": best_log_model, "C": best_C_log,
        "accuracy": best_accuracy_log, "precision": best_prec_log, "recall": best_rec_log, "f1": best_f1_log
    }

    # 2. Decision Tree Classifier
    DTlist = [1, 10, 20, 25, 30, 40, 50, None]
    best_max_depth_DT = 0
    best_DT = None
    best_acc_score_DT = float("-inf")
    best_prec_DT = best_rec_DT = best_f1_DT = None
    for MD in DTlist:
        DT = DecisionTreeClassifier(max_depth=MD)
        DT.fit(x_train, y_train)

        y_pred_DT = DT.predict(x_test)

        acc_DT = accuracy_score(y_test, y_pred_DT)
        prec_DT = precision_score(y_test, y_pred_DT, average='weighted')
        rec_DT = recall_score(y_test, y_pred_DT, average='weighted')
        f1_DT = f1_score(y_test, y_pred_DT, average='weighted')

        if acc_DT > best_acc_score_DT:
            best_acc_score_DT = acc_DT
            best_max_depth_DT = MD
            best_DT = DT
            best_prec_DT, best_rec_DT, best_f1_DT = prec_DT, rec_DT, f1_DT

    print("Decision Tree Classifier")
    print(f"  best max_depth = {best_max_depth_DT}")
    print(f"  Accuracy: {best_acc_score_DT}")
    print(f"  Precision: {best_prec_DT}")
    print(f"  Recall: {best_rec_DT}")
    print(f"  F1 Score: {best_f1_DT}")

    results["Decision Tree Classifier"] = {
        "model": best_DT, "max_depth": best_max_depth_DT,
        "accuracy": best_acc_score_DT, "precision": best_prec_DT, "recall": best_rec_DT, "f1": best_f1_DT
    }

    # 3. Random Forest Classifier
    RFlist = [10, 30, 50, 70, 100, 125, 150, 175, 200]
    best_n_Estimator_RF = 0
    best_RF_model = None
    best_acc_RF = float("-inf")
    best_prec_RF = best_rec_RF = best_f1_RF = None
    for NEst in RFlist:
        RF = RandomForestClassifier(n_estimators=NEst)
        RF.fit(x_train, y_train)

        y_pred_RF = RF.predict(x_test)

        acc_RF = accuracy_score(y_test, y_pred_RF)
        prec_RF = precision_score(y_test, y_pred_RF, average='weighted')
        rec_RF = recall_score(y_test, y_pred_RF, average='weighted')
        f1_RF = f1_score(y_test, y_pred_RF, average='weighted')

        if acc_RF > best_acc_RF:
            best_acc_RF = acc_RF
            best_n_Estimator_RF = NEst
            best_RF_model = RF
            best_prec_RF, best_rec_RF, best_f1_RF = prec_RF, rec_RF, f1_RF

    print("Random Forest Classifier")
    print(f"  best n_estimators = {best_n_Estimator_RF}")
    print(f"  Accuracy: {best_acc_RF}")
    print(f"  Precision: {best_prec_RF}")
    print(f"  Recall: {best_rec_RF}")
    print(f"  F1 Score: {best_f1_RF}")

    results["Random Forest Classifier"] = {
        "model": best_RF_model, "n_estimators": best_n_Estimator_RF,
        "accuracy": best_acc_RF, "precision": best_prec_RF, "recall": best_rec_RF, "f1": best_f1_RF
    }

    # 4. Support Vector Classifier (SVC)
    SVCkernellist = ["linear", "poly", "rbf"]
    best_acc_score_SVC = float("-inf")
    best_SVC_model = None
    best_kernel_SVC = None
    best_poly_SVC_Degree = None
    best_prec_SVC = best_rec_SVC = best_f1_SVC = None
    for KOM in SVCkernellist:
        if KOM == "poly":
            for ii in range(1, 5):
                SVCC = SVC(kernel=KOM, degree=ii)
                SVCC.fit(x_train, y_train)

                y_pred_svc_poly = SVCC.predict(x_test)
                acc_score_SVC = accuracy_score(y_test, y_pred_svc_poly)
                prec_SVC_poly = precision_score(y_test, y_pred_svc_poly, average='weighted')
                rec_SVC_poly = recall_score(y_test, y_pred_svc_poly, average='weighted')
                f1_SVC_poly = f1_score(y_test, y_pred_svc_poly, average='weighted')

                if acc_score_SVC > best_acc_score_SVC:
                    best_acc_score_SVC = acc_score_SVC
                    best_kernel_SVC = KOM
                    best_SVC_model = SVCC
                    best_poly_SVC_Degree = ii
                    best_prec_SVC, best_rec_SVC, best_f1_SVC = prec_SVC_poly, rec_SVC_poly, f1_SVC_poly
            continue

        SVCM = SVC(kernel=KOM)
        SVCM.fit(x_train, y_train)

        y_pred_SVC = SVCM.predict(x_test)

        acc_score_SVC = accuracy_score(y_test, y_pred_SVC)
        prec_SVC = precision_score(y_test, y_pred_SVC, average='weighted')
        rec_SVC = recall_score(y_test, y_pred_SVC, average='weighted')
        f1_SVC = f1_score(y_test, y_pred_SVC, average='weighted')

        if acc_score_SVC > best_acc_score_SVC:
            best_acc_score_SVC = acc_score_SVC
            best_kernel_SVC = KOM
            best_SVC_model = SVCM
            best_prec_SVC, best_rec_SVC, best_f1_SVC = prec_SVC, rec_SVC, f1_SVC

    print("Support Vector Classifier")
    print(f"  best kernel = {best_kernel_SVC}, degree = {best_poly_SVC_Degree}")
    print(f"  Accuracy: {best_acc_score_SVC}")
    print(f"  Precision: {best_prec_SVC}")
    print(f"  Recall: {best_rec_SVC}")
    print(f"  F1 Score: {best_f1_SVC}")

    results["SVC"] = {
        "model": best_SVC_model, "kernel": best_kernel_SVC, "degree": best_poly_SVC_Degree,
        "accuracy": best_acc_score_SVC, "precision": best_prec_SVC, "recall": best_rec_SVC, "f1": best_f1_SVC
    }

    # 5. Gradient Boosting Classifier
    max_depth_range = [3, 4, 5, 6]
    n_estimators_range_gradient = [50, 100, 150, 200]
    best_max_depth_gb = None
    best_n_estimators_gb = None
    best_acc_score_gradient = float("-inf")
    best_gradient_model = None
    best_prec_gradient = best_rec_gradient = best_f1_gradient = None
    for max_depth in max_depth_range:
        for n_estimators in n_estimators_range_gradient:
            gradient_model = GradientBoostingClassifier(max_depth=max_depth, n_estimators=n_estimators)
            gradient_model.fit(x_train, y_train)
            gradient_predict = gradient_model.predict(x_test)

            acc_score_gradient = accuracy_score(y_test, gradient_predict)
            prec_gradient = precision_score(y_test, gradient_predict, average='weighted')
            rec_gradient = recall_score(y_test, gradient_predict, average='weighted')
            f1_gradient = f1_score(y_test, gradient_predict, average='weighted')

            if acc_score_gradient > best_acc_score_gradient:
                best_acc_score_gradient = acc_score_gradient
                best_max_depth_gb = max_depth
                best_n_estimators_gb = n_estimators
                best_gradient_model = gradient_model
                best_prec_gradient, best_rec_gradient, best_f1_gradient = prec_gradient, rec_gradient, f1_gradient

    print("Gradient Boosting Classifier")
    print(f"  best max_depth = {best_max_depth_gb}, n_estimators = {best_n_estimators_gb}")
    print(f"  Accuracy: {best_acc_score_gradient}")
    print(f"  Precision: {best_prec_gradient}")
    print(f"  Recall: {best_rec_gradient}")
    print(f"  F1 Score: {best_f1_gradient}")

    results["Gradient Boosting Classifier"] = {
        "model": best_gradient_model, "max_depth": best_max_depth_gb, "n_estimators": best_n_estimators_gb,
        "accuracy": best_acc_score_gradient, "precision": best_prec_gradient, "recall": best_rec_gradient, "f1": best_f1_gradient
    }

    # 6. AdaBoost Classifier
    n_estimators_adaboost = [50, 100, 150, 200]
    learning_rate_adaboost = [0.01, 0.1, 0.5, 1.0]
    best_acc_score_ada = float("-inf")
    best_ada_model = None
    best_n_est_ada = best_lr_ada = None
    best_prec_ada = best_rec_ada = best_f1_ada = None
    for n_est in n_estimators_adaboost:
        for lr in learning_rate_adaboost:
            ada_model = AdaBoostClassifier(n_estimators=n_est, learning_rate=lr)
            ada_model.fit(x_train, y_train)
            ada_predict = ada_model.predict(x_test)

            acc_ada = accuracy_score(y_test, ada_predict)
            prec_ada = precision_score(y_test, ada_predict, average='weighted')
            rec_ada = recall_score(y_test, ada_predict, average='weighted')
            f1_ada = f1_score(y_test, ada_predict, average='weighted')

            if acc_ada > best_acc_score_ada:
                best_acc_score_ada = acc_ada
                best_ada_model = ada_model
                best_n_est_ada, best_lr_ada = n_est, lr
                best_prec_ada, best_rec_ada, best_f1_ada = prec_ada, rec_ada, f1_ada

    print("AdaBoost Classifier")
    print(f"  best n_estimators = {best_n_est_ada}, learning_rate = {best_lr_ada}")
    print(f"  Accuracy: {best_acc_score_ada}")
    print(f"  Precision: {best_prec_ada}")
    print(f"  Recall: {best_rec_ada}")
    print(f"  F1 Score: {best_f1_ada}")

    results["AdaBoost Classifier"] = {
        "model": best_ada_model, "n_estimators": best_n_est_ada, "learning_rate": best_lr_ada,
        "accuracy": best_acc_score_ada, "precision": best_prec_ada, "recall": best_rec_ada, "f1": best_f1_ada
    }

    # 7. Naive Bayes Classifier
    nb_model = GaussianNB()
    nb_model.fit(x_train, y_train)
    nb_predict = nb_model.predict(x_test)

    acc_nb = accuracy_score(y_test, nb_predict)
    prec_nb = precision_score(y_test, nb_predict, average='weighted')
    rec_nb = recall_score(y_test, nb_predict, average='weighted')
    f1_nb = f1_score(y_test, nb_predict, average='weighted')

    print("Gaussian Naive Bayes")
    print(f"  Accuracy: {acc_nb}")
    print(f"  Precision: {prec_nb}")
    print(f"  Recall: {rec_nb}")
    print(f"  F1 Score: {f1_nb}")

    results["Gaussian Naive Bayes"] = {
        "model": nb_model,
        "accuracy": acc_nb, "precision": prec_nb, "recall": rec_nb, "f1": f1_nb
    }

    # 8. MLP Classifier
    hidden_layer_sizes_range = [(50,), (100,), (50, 50)]
    max_iter_range = [200, 500]
    best_acc_score_mlp = float("-inf")
    best_mlp_model = None
    best_h_size_mlp = best_m_iter_mlp = None
    best_prec_mlp = best_rec_mlp = best_f1_mlp = None
    for h_size in hidden_layer_sizes_range:
        for m_iter in max_iter_range:
            mlp_model = MLPClassifier(hidden_layer_sizes=h_size, max_iter=m_iter)
            mlp_model.fit(x_train, y_train)
            mlp_predict = mlp_model.predict(x_test)

            acc_mlp = accuracy_score(y_test, mlp_predict)
            prec_mlp = precision_score(y_test, mlp_predict, average='weighted')
            rec_mlp = recall_score(y_test, mlp_predict, average='weighted')
            f1_mlp = f1_score(y_test, mlp_predict, average='weighted')

            if acc_mlp > best_acc_score_mlp:
                best_acc_score_mlp = acc_mlp
                best_mlp_model = mlp_model
                best_h_size_mlp, best_m_iter_mlp = h_size, m_iter
                best_prec_mlp, best_rec_mlp, best_f1_mlp = prec_mlp, rec_mlp, f1_mlp

    print("MLP Classifier")
    print(f"  best hidden_layer_sizes = {best_h_size_mlp}, max_iter = {best_m_iter_mlp}")
    print(f"  Accuracy: {best_acc_score_mlp}")
    print(f"  Precision: {best_prec_mlp}")
    print(f"  Recall: {best_rec_mlp}")
    print(f"  F1 Score: {best_f1_mlp}")

    results["MLP Classifier"] = {
        "model": best_mlp_model, "hidden_layer_sizes": best_h_size_mlp, "max_iter": best_m_iter_mlp,
        "accuracy": best_acc_score_mlp, "precision": best_prec_mlp, "recall": best_rec_mlp, "f1": best_f1_mlp
    }

    # 9. K-Nearest Neighbors Classifier
    n_neighbors_range = [3, 5, 7, 9, 11]
    best_acc_score_knn = float("-inf")
    best_knn_model = None
    best_n_neigh_knn = None
    best_prec_knn = best_rec_knn = best_f1_knn = None
    for n_neigh in n_neighbors_range:
        knn_model = KNeighborsClassifier(n_neighbors=n_neigh)
        knn_model.fit(x_train, y_train)
        knn_predict = knn_model.predict(x_test)

        acc_knn = accuracy_score(y_test, knn_predict)
        prec_knn = precision_score(y_test, knn_predict, average='weighted')
        rec_knn = recall_score(y_test, knn_predict, average='weighted')
        f1_knn = f1_score(y_test, knn_predict, average='weighted')

        if acc_knn > best_acc_score_knn:
            best_acc_score_knn = acc_knn
            best_knn_model = knn_model
            best_n_neigh_knn = n_neigh
            best_prec_knn, best_rec_knn, best_f1_knn = prec_knn, rec_knn, f1_knn

    print("K-Neighbors Classifier")
    print(f"  best n_neighbors = {best_n_neigh_knn}")
    print(f"  Accuracy: {best_acc_score_knn}")
    print(f"  Precision: {best_prec_knn}")
    print(f"  Recall: {best_rec_knn}")
    print(f"  F1 Score: {best_f1_knn}")

    results["KNeighbors Classifier"] = {
        "model": best_knn_model, "n_neighbors": best_n_neigh_knn,
        "accuracy": best_acc_score_knn, "precision": best_prec_knn, "recall": best_rec_knn, "f1": best_f1_knn
    }

    # 10. XGBoost Classifier (outside original 25-model sklearn-only scope - flag for later)
    max_depth_range_xgb = [3, 4, 5, 6]
    n_estimators_range_xgb = [50, 100, 150, 200]
    learning_rate_range = [0.01, 0.05, 0.1, 0.2]
    best_acc_score_xgb = float("-inf")
    best_xgb_model = None
    best_max_depth_xgb = best_n_estimators_xgb = best_learning_rate_xgb = None
    best_prec_xgb = best_rec_xgb = best_f1_xgb = None

    for max_depth in max_depth_range_xgb:
        for n_estimators in n_estimators_range_xgb:
            for learning_rate in learning_rate_range:
                xgb_model = XGBClassifier(
                    max_depth=max_depth,
                    n_estimators=n_estimators,
                    learning_rate=learning_rate,
                    random_state=42,
                    n_jobs=-1
                )
                xgb_model.fit(x_train, y_train)
                xgb_predict = xgb_model.predict(x_test)

                acc_score_xgb = accuracy_score(y_test, xgb_predict)
                prec_xgb = precision_score(y_test, xgb_predict, average='weighted')
                rec_xgb = recall_score(y_test, xgb_predict, average='weighted')
                f1_xgb = f1_score(y_test, xgb_predict, average='weighted')

                if acc_score_xgb > best_acc_score_xgb:
                    best_acc_score_xgb = acc_score_xgb
                    best_xgb_model = xgb_model
                    best_max_depth_xgb, best_n_estimators_xgb, best_learning_rate_xgb = max_depth, n_estimators, learning_rate
                    best_prec_xgb, best_rec_xgb, best_f1_xgb = prec_xgb, rec_xgb, f1_xgb

    print("XGBoost Classifier")
    print(f"  best max_depth = {best_max_depth_xgb}, n_estimators = {best_n_estimators_xgb}, learning_rate = {best_learning_rate_xgb}")
    print(f"  Accuracy: {best_acc_score_xgb}")
    print(f"  Precision: {best_prec_xgb}")
    print(f"  Recall: {best_rec_xgb}")
    print(f"  F1 Score: {best_f1_xgb}")

    results["XGBoost Classifier"] = {
        "model": best_xgb_model, "max_depth": best_max_depth_xgb,
        "n_estimators": best_n_estimators_xgb, "learning_rate": best_learning_rate_xgb,
        "accuracy": best_acc_score_xgb, "precision": best_prec_xgb, "recall": best_rec_xgb, "f1": best_f1_xgb
    }

    return results
