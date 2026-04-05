from sklearn.linear_model import LinearRegression

# Dataset
data = {
    'Area': [800,1000,1200,1500,1800,2000,2300,2600,3000,3500],
    'Bedrooms': [2,2,3,3,3,4,4,4,5,5],
    'Bathrooms': [1,1,2,2,2,3,3,3,4,4],
    'Price': [40,50,60,75,90,110,130,150,180,210]
}

df = pd.DataFrame(data)

X = df[['Area','Bedrooms','Bathrooms']]
y = df['Price']

X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.2,random_state=42)

model = LinearRegression()
model.fit(X_train, y_train)

print("Model trained successfully")
