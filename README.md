# HR-ANALYTIS
HR Employee Attrition - AI/ML Analysis This notebook trains a classification model to predict employee attrition and identifies key risk factors.
{
  "metadata": {
    "kernelspec": {
      "display_name": "Jupyter Notebook",
      "name": "jupyter"
    }
  },
  "nbformat": 4,
  "nbformat_minor": 5,
  "cells": [
    {
      "id": "68f78d56-f5c4-49e6-ab48-2e97374838db",
      "cell_type": "markdown",
      "metadata": {
        "codeCollapsed": false
      },
      "source": "# HR Employee Attrition - AI/ML Analysis\nThis notebook trains a classification model to predict employee attrition and identifies key risk factors."
    },
    {
      "id": "d585f3d7-bf3b-4516-b2e8-8e3e63a53208",
      "cell_type": "code",
      "metadata": {
        "resultVariableName": "df_raw",
        "language": "sql",
        "title": "Load HR Data"
      },
      "source": "%%sql -r df_raw\nSELECT * FROM HR_AI_DB.HR_ANALYTICS.HR_EMPLOYEES",
      "outputs": [],
      "execution_count": null
    },
    {
      "id": "38e29589-a323-4d7b-bc08-9450b2348eec",
      "cell_type": "code",
      "metadata": {
        "language": "python",
        "title": "Import Libraries & Explore Data"
      },
      "source": "import pandas as pd\nimport numpy as np\nfrom sklearn.model_selection import train_test_split\nfrom sklearn.ensemble import GradientBoostingClassifier\nfrom sklearn.preprocessing import LabelEncoder\nfrom sklearn.metrics import classification_report, accuracy_score, roc_auc_score\nimport matplotlib.pyplot as plt\n\ndf = df_raw.to_pandas()\nprint(f\"Dataset shape: {df.shape}\")\nprint(f\"\\nAttrition distribution:\")\nprint(df['ATTRITION'].value_counts())\nprint(f\"\\nAttrition rate: {(df['ATTRITION']=='Yes').mean()*100:.1f}%\")",
      "outputs": [],
      "execution_count": null
    },
    {
      "id": "bc8d5e40-d3c5-4ad3-a188-0643ff6e14a3",
      "cell_type": "code",
      "metadata": {
        "language": "python",
        "title": "Feature Engineering & Train/Test Split"
      },
      "source": "le = LabelEncoder()\ndf['ATTRITION_ENCODED'] = le.fit_transform(df['ATTRITION'])\n\ncategorical_cols = ['BUSINESSTRAVEL', 'DEPARTMENT', 'EDUCATIONFIELD', 'GENDER', 'JOBROLE', 'MARITALSTATUS', 'OVERTIME', 'OVER18']\ndf_encoded = pd.get_dummies(df, columns=categorical_cols, drop_first=True)\n\ndrop_cols = ['ATTRITION', 'EMPLOYEECOUNT', 'EMPLOYEENUMBER', 'STANDARDHOURS', 'OVER18_Y']\ndrop_cols = [c for c in drop_cols if c in df_encoded.columns]\ndf_encoded = df_encoded.drop(columns=drop_cols)\n\ny = df_encoded['ATTRITION_ENCODED']\nX = df_encoded.drop(columns=['ATTRITION_ENCODED'])\n\nX_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)\nprint(f\"Training set: {X_train.shape[0]} samples\")\nprint(f\"Test set: {X_test.shape[0]} samples\")",
      "outputs": [],
      "execution_count": null
    },
    {
      "id": "b584b89b-3201-4766-bc9a-33d61966356b",
      "cell_type": "code",
      "metadata": {
        "language": "python",
        "title": "Train Gradient Boosting Model"
      },
      "source": "model = GradientBoostingClassifier(\n    n_estimators=200,\n    max_depth=4,\n    learning_rate=0.1,\n    random_state=42\n)\nmodel.fit(X_train, y_train)\n\ny_pred = model.predict(X_test)\ny_proba = model.predict_proba(X_test)[:, 1]\n\nacc = accuracy_score(y_test, y_pred)\nauc = roc_auc_score(y_test, y_proba)\n\nprint(f\"Model Accuracy: {acc:.4f}\")\nprint(f\"ROC AUC Score: {auc:.4f}\")\nprint(f\"\\nClassification Report:\")\nprint(classification_report(y_test, y_pred, target_names=['No Attrition', 'Attrition']))",
      "outputs": [],
      "execution_count": null
    },
    {
      "id": "fb78002a-c249-48e2-b2a3-1105133b4a33",
      "cell_type": "code",
      "metadata": {
        "language": "python",
        "title": "Feature Importance & AI Insights"
      },
      "source": "feature_importance = pd.DataFrame({\n    'feature': X.columns,\n    'importance': model.feature_importances_\n}).sort_values('importance', ascending=False).head(15)\n\nfig, ax = plt.subplots(figsize=(10, 6))\nax.barh(feature_importance['feature'][::-1], feature_importance['importance'][::-1], color='steelblue')\nax.set_xlabel('Feature Importance')\nax.set_title('Top 15 Factors Driving Employee Attrition')\nplt.tight_layout()\nplt.show()\n\nprint(\"\\n--- AI INSIGHTS ---\")\nprint(\"Top attrition risk factors:\")\nfor i, row in feature_importance.head(5).iterrows():\n    print(f\"  {row['feature']}: {row['importance']:.4f}\")",
      "outputs": [],
      "execution_count": null
    },
    {
      "id": "a04c0cd3-74cd-487e-af1b-49261f20b284",
      "cell_type": "code",
      "metadata": {
        "language": "python",
        "title": "Predict Attrition Risk Scores"
      },
      "source": "df['ATTRITION_RISK_SCORE'] = model.predict_proba(\n    pd.get_dummies(df.drop(columns=['ATTRITION', 'ATTRITION_ENCODED', 'EMPLOYEECOUNT', 'EMPLOYEENUMBER', 'STANDARDHOURS'] + \n                          [c for c in df.columns if c.startswith('OVER18')]),\n                   columns=['BUSINESSTRAVEL', 'DEPARTMENT', 'EDUCATIONFIELD', 'GENDER', 'JOBROLE', 'MARITALSTATUS', 'OVERTIME'],\n                   drop_first=True).reindex(columns=X.columns, fill_value=0)\n)[:, 1]\n\nhigh_risk = df[df['ATTRITION_RISK_SCORE'] > 0.5][['EMPLOYEENUMBER', 'JOBROLE', 'DEPARTMENT', 'MONTHLYINCOME', 'YEARSATCOMPANY', 'ATTRITION_RISK_SCORE']]\nhigh_risk = high_risk.sort_values('ATTRITION_RISK_SCORE', ascending=False)\n\nprint(f\"High-risk employees (score > 0.5): {len(high_risk)} out of {len(df)}\")\nprint(f\"\\nTop 10 highest risk employees:\")\nhigh_risk.head(10)",
      "outputs": [],
      "execution_count": null
    },
    {
      "id": "6f23aab0-095e-4363-a777-d6e2c958af2c",
      "cell_type": "code",
      "metadata": {
        "language": "python",
        "title": "Save Predictions to Snowflake"
      },
      "source": "from snowflake.snowpark.context import get_active_session\n\nsession = get_active_session()\n\nrisk_df = df[['EMPLOYEENUMBER', 'ATTRITION_RISK_SCORE', 'JOBROLE', 'DEPARTMENT', 'AGE', 'MONTHLYINCOME', 'YEARSATCOMPANY', 'OVERTIME', 'JOBSATISFACTION', 'ENVIRONMENTSATISFACTION', 'WORKLIFEBALANCE']].copy()\nrisk_df['RISK_LEVEL'] = pd.cut(risk_df['ATTRITION_RISK_SCORE'], bins=[0, 0.3, 0.5, 1.0], labels=['Low', 'Medium', 'High'])\n\nsnow_df = session.create_dataframe(risk_df)\nsnow_df.write.mode('overwrite').save_as_table('HR_AI_DB.HR_ANALYTICS.HR_ATTRITION_PREDICTIONS')\n\nprint(\"Predictions saved to HR_AI_DB.HR_ANALYTICS.HR_ATTRITION_PREDICTIONS\")\nprint(f\"\\nRisk level distribution:\")\nprint(risk_df['RISK_LEVEL'].value_counts())",
      "outputs": [],
      "execution_count": null
    }
  ]
}
