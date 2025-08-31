from flask import Flask, render_template, request, redirect, url_for
import joblib

app = Flask(__name__)

# Load scaler and model once at startup
scaler = joblib.load('scaler_model.pkl')
model = joblib.load('ml_model.pkl')

@app.route("/")
def welcome():
    return render_template("welcome.html")

@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        name = request.form['Name']
        username = request.form['Username']
        password = request.form['Password']
        # Save user or process registration here
        return redirect(url_for('loginpage'))  # Redirect to login after registration
    return render_template('register.html')  # Show registration form on GET

@app.route('/loginpage', methods=['GET', 'POST'])
def loginpage():
    if request.method == 'POST':
        username = request.form['Username']
        password = request.form['Password']
        # Validate user here if needed
        return redirect(url_for('home'))  # Redirect to home after login
    return render_template("loginpage.html")  # Show login form on GET

@app.route('/home')
def home():
    return render_template("home.html")

@app.route('/predict', methods=['POST'])
def predict():
    gender_map = {'Male': 1, 'Female': 0}
    edu_map = {'School': 0, 'Under Graduation': 1, 'Post Graduation': 2}
    yesno_map = {'Yes': 1, 'No': 0}

    lis = []
    lis.append(gender_map[request.form['Gender']])
    lis.append(edu_map[request.form['Education Level']])
    lis.append(yesno_map[request.form['Feeling down, depressed, or hopeless']])
    lis.append(yesno_map[request.form['Little interest or pleasure in doing things']])
    lis.append(yesno_map[request.form['Are you having proper sleep or not minimum 6hrs daily']])
    lis.append(yesno_map[request.form['Feeling tired or having little energy']])
    lis.append(yesno_map[request.form['Taking Proper Meal or Not']])
    lis.append(yesno_map[request.form['Feeling bad about yourself or that you are a failure or not have let yourself or your family down']])
    lis.append(yesno_map[request.form['Did you feel trouble on concentrating on things, such as reading the newspaper or studying or reading books or while watching television and etc...']])
    lis.append(yesno_map[request.form['Moving or speaking so slowly that other people could have noticed Or being so restless that you have been moving around a lot more than']])
    lis.append(yesno_map[request.form['Thoughts that you would be better off dead or of hurting yourself in some way']])
    lis.append(yesno_map[request.form['Did you live with your family or not']])
    lis.append(yesno_map[request.form['Do you have part-time or full-time job?']])
    lis.append(float(request.form['How many hours do you spend studying each day(Self Studying)?']))
    lis.append(float(request.form['How many hour do you spend electronic gadgets (e.g. mobile phone, computer, laptop, PSP, PS4.0, Wii, etc.)']))
    lis.append(float(request.form['How many hours do you spend on social media per day?']))
    lis.append(float(request.form['How many hours of physical activity or exercise do you engage in weekly?']))
    lis.append(yesno_map[request.form['Do you consume substances such as alcohol, tobacco, or drugs?']])
    lis.append(float(request.form['Your Last Year Percentage']))

    print("Form keys received:", list(request.form.keys()))
    print("Feature vector length:", len(lis))  # Should be 19

    scaled_input = scaler.transform([lis])
    prediction = model.predict(scaled_input)[0]
    return render_template("result.html", prediction=prediction)




if __name__ == "__main__":
    app.run(debug=True)
