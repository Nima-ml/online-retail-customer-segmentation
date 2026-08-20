import pandas as pd
from sklearn.preprocessing import StandardScaler
import numpy as np
from sklearn.cluster import KMeans
import matplotlib.pyplot as  plt
from sklearn.metrics import silhouette_score


df=pd.read_csv('online-retail-dataset.csv',dtype={'InvoiceNo' : str})

print(f"the shape of it is: {df.shape}")
f"the info is: {df.info()}"
print(f"the description is: {df.describe()}")
print(f"the columns are: {df.columns}")


print(f"the amount of nulls: {df.isnull().sum()}")
print(f"the duplicates are: {df.duplicated().sum()}")
df=df.drop_duplicates()


mask_c = df['InvoiceNo'].astype(str).str.startswith('C')
print("Count of invoices starting with C:", mask_c.sum())
print(df.loc[mask_c, ['InvoiceNo', 'Quantity', 'UnitPrice', 'CustomerID']].head(10))

mask_return=(df['InvoiceNo'].astype(str).str.startswith('C') | (df['Quantity']<0))
df.loc[mask_return,'OrderType'] = "Return"
df.loc[~mask_return,'OrderType'] = "Purchased"

print(df['OrderType'].value_counts())

df = df.dropna(subset=['CustomerID', 'Quantity', 'UnitPrice']).copy()

purchases = df[(df['OrderType'] == 'Purchased') &
               (df['Quantity'] > 0) &
               (df['UnitPrice'] > 0)].copy()


returned = df[(df['OrderType'] == 'Return') &
              (df['Quantity'] < 0) &
              (df['UnitPrice'] > 0)].copy()


print(f"Purchase rows: {len(purchases):,}")
print(f"Return rows: {len(returned):,}")
print(f"InvoiceDate dtype in purchases: {purchases['InvoiceDate'].dtype}")



# 1. Total purchased quantity per customer
purch_qty = purchases.groupby('CustomerID')['Quantity'].sum().reset_index(name='TotalPurchasedQty')
# 2. For returns, we need the absolute quantity returned
returned['ReturnedQty'] = returned['Quantity'].abs()

# 3. Total returned quantity per customer
return_qty = returned.groupby('CustomerID')['ReturnedQty'].sum().reset_index(name='TotalReturnedQty')

# 4. Merge purchased and returned quantities
customer_behaviour = pd.merge(purch_qty, return_qty, on='CustomerID', how='left')

# 5. Fill missing return quantities with 0
customer_behaviour['TotalReturnedQty'] = customer_behaviour['TotalReturnedQty'].fillna(0)

# 6. Compute return rate as percentage
customer_behaviour['Return_rate'] = (customer_behaviour['TotalReturnedQty'] / customer_behaviour['TotalPurchasedQty']) * 100


purchases['InvoiceDate']=pd.to_datetime(purchases['InvoiceDate'])
print(purchases['InvoiceDate'].head())

purchases['TotalPrice']=purchases['Quantity'] * purchases['UnitPrice']

print(f" the final results are: {purchases}.head()")

ref_date=purchases['InvoiceDate'].max() + pd.Timedelta(days=1)

print(f" The data type is: {purchases['InvoiceDate'].dtype}")

rfm=purchases.groupby('CustomerID').agg({

    'InvoiceDate' : lambda x: (ref_date - x.max()).days,
    'InvoiceNo' : 'nunique',
    'TotalPrice' : 'sum'
}).reset_index()

rfm.columns=['CustomerID','Recency','Frequency','Monetary']

print(f"the first 10 rows of rfm are : {rfm.head(10)}")



print(f'customer behaviour is:{customer_behaviour}.head() ')

final_df=pd.merge(customer_behaviour,rfm,on='CustomerID',how='inner')
print(f"the final df first 10 rows are: {final_df.head(10)}")


features=['Return_rate','Recency','Frequency','Monetary']
X=final_df[features]


print(f"the skewness of each column is: {X.skew()}")

X_log=np.log1p(X)
print(f"the skewness of each column logged is: {X_log.skew()}")

scaler=StandardScaler()
X_scaled=scaler.fit_transform(X_log)


inertia=[]

for k in range(2,11):
    kmeans=KMeans(n_clusters=k,random_state=42,n_init=10)
    kmeans.fit(X_scaled)
    inertia.append(kmeans.inertia_)

plt.plot(range(2,11), inertia )
plt.xlabel('Number of Clusters (K)')
plt.ylabel('Inertia')
plt.title('Elbow Method')
plt.savefig('elbow.png')  
plt.close()               



silhouette_scores=[]
for k in range(2, 11):
    kmeans = KMeans(n_clusters=k, random_state=42,n_init=10)
    kmeans.fit(X_scaled)
    score = silhouette_score(X_scaled, kmeans.labels_) 
    silhouette_scores.append(score)

plt.plot(range(2, 11), silhouette_scores)
plt.xlabel('Number of Clusters (K)') 
plt.ylabel('silouhette scores')
plt.title('sillouhette score')
plt.savefig('silhouette.png')
plt.close()


best_k = silhouette_scores.index(max(silhouette_scores)) + 2
print(f"Best K: {best_k}")
print(f"All Scores: {silhouette_scores}")


# Alternatively, for business interpretability, we force 4 segments.
# best_k = 4  
best_k=4

kmeans_main=KMeans(n_clusters=best_k,random_state=42,n_init=10)
kmeans_main.fit(X_scaled)


final_df['cluster']= kmeans_main.labels_
cluster_summary=final_df.groupby('cluster')[['Return_rate', 'Recency', 'Frequency', 'Monetary']].mean().reset_index()
print(f"the cluster summary is: {cluster_summary}")


cluster_names = {
    0: '🏆 Champions',      # Low Recency, High Frequency, High Monetary, Low Return
    1: '😴 Hibernating',    # High Recency, Low Frequency, Low Monetary
    2: '💎 Loyal',          # Moderate Recency, Moderate Frequency, Moderate Monetary
    3: '⚠️ Problematic'     # Extremely High Return Rate (194%!)
}

final_df['Segment'] = final_df['cluster'].map(cluster_names)
print(final_df['Segment'].value_counts())
