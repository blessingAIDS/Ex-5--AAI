<H3>ENTER YOUR NAME: BLESSING S </H3>
<H3>ENTER YOUR REGISTER NO.: 212224230039</H3>
<H3>EX. NO.5</H3>
<H3>DATE: </H3>
<H1 ALIGN =CENTER> Implementation of Kalman Filter</H1>
<H3>Aim:</H3> To Construct a Python Code to implement the Kalman filter to predict the position and velocity of an object.
<H3>Algorithm:</H3>
Step 1: Define the state transition model F, the observation model H, the process noise covariance Q, the measurement noise covariance R, the initial state estimate x0, and the initial error covariance P0.<BR>
Step 2:  Create a KalmanFilter object with these parameters.<BR>
Step 3: Simulate the movement of the object for a number of time steps, generating true states and measurements. <BR>
Step 3: For each measurement, predict the next state using kf.predict().<BR>
Step 4: Update the state estimate based on the measurement using kf.update().<BR>
Step 5: Store the estimated state in a list.<BR>
Step 6: Plot the true and estimated positions.<BR>

<br>

### Program: 

```python
import numpy as np
import matplotlib.pyplot as plt
class KalmanFilter:
    def __init__(self,F,H,Q,R,p0,x0):
        self.F=F
        self.H=H
        self.Q=Q
        self.R=R
        self.P=p0
        self.X=x0
    def predict(self):
        self.X=self.F@self.X
        self.P=self.F@self.P@self.F.T+self.Q
    def update(self,z):
        y=z-self.H@self.X
        s=self.H@self.P@self.H.T+self.R #innovation covariance
        K=self.P@self.H.T@np.linalg.inv(s) #KALMAN GAIN
        self.X=self.X+K@y
        self.P=np.dot(np.eye(self.F.shape[0])-K@self.H,self.P)
        
dt=0.1
F=np.array([[1,dt],[0,1]])
H=np.array([[1,0]])
R=np.array([[1]])
Q=np.diag([0.1,0.1])
p0=np.diag([1,1])
x0=np.array([0,0])
truestates=[]
measurements=[]
for i in range(100):
    truestates.append([i*dt,1])
    measurements.append(i*dt+np.random.normal(scale=1))
#print(truestates)

kf=KalmanFilter(F,H,Q,R,p0,x0)
estimatedstates=[]
for z in measurements:
    kf.predict()
    kf.update(z)
    estimatedstates.append(kf.X)
    
plt.plot([s[0] for s in truestates],label="True States")
plt.plot([s  for s in measurements],label="Measurements")
plt.plot([s[0] for s in estimatedstates],label="Estimated States")
plt.legend()
plt.show()
```

### Output:

<img width="665" height="405" alt="image" src="https://github.com/user-attachments/assets/ed6d6071-9fff-4b46-b8cb-0a4d173aa531" />


### Results:
Thus, Kalman filter is implemented to predict the next position and velocity in Python.



