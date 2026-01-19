import joblib
def main():
    model=joblib.load("model/spam_model.pkl")
    msg=input("enter a message:").strip()
    pred=model.predict([msg])[0]
    print("\nprediction:",pred.upper())
if __name__ == "__main__": 
    main()    

