# Model evaluation

Held-out test split: 20% of tickets, stratified.

## category

- Accuracy: 0.970
- Macro F1: 0.970

```
                    precision    recall  f1-score   support

account_management      1.000     0.935     0.966        46
           billing      0.976     0.976     0.976        42
          delivery      0.949     0.974     0.961        38
      login_access      0.951     1.000     0.975        39
   technical_issue      0.971     0.971     0.971        35

          accuracy                          0.970       200
         macro avg      0.970     0.971     0.970       200
      weighted avg      0.971     0.970     0.970       200
```

Confusion matrix (rows = actual, columns = predicted):

```
                    account_management  billing  delivery  login_access  technical_issue
account_management                  43        1         0             1                1
billing                              0       41         1             0                0
delivery                             0        0        37             1                0
login_access                         0        0         0            39                0
technical_issue                      0        0         1             0               34
```

## priority

- Accuracy: 0.700
- Macro F1: 0.694

```
              precision    recall  f1-score   support

        high      1.000     0.938     0.968        65
         low      0.439     0.490     0.463        51
      medium      0.659     0.643     0.651        84

    accuracy                          0.700       200
   macro avg      0.699     0.691     0.694       200
weighted avg      0.713     0.700     0.706       200
```

Confusion matrix (rows = actual, columns = predicted):

```
        high  low  medium
high      61    2       2
low        0   25      26
medium     0   30      54
```
