import random

secret=random.randint(1,20)
attempt=0
max_attempt=5

while(max_attempt>=attempt):
    guess=int(input("guess th number: "))
    attempt +=1
    if(secret==guess):
        print("succed")
        print(f"you guessed in {attempt} attempt")
        break
    elif(guess>secret):
        print("too high")
        continue

    elif(guess<secret):
        print("too low")
        continue

    else:
        print(f"correct aswer was :{secret}")