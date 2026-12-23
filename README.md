# Decision trees on the Wall-Following Robot dataset

Álvaro Vega González

Analysis of the [Wall-Following Robot Navigation Data](https://archive.ics.uci.edu/dataset/194/wall+following+robot+navigation+data) dataset from the UCI repository using decision trees. While analysing the first tree I found that the documentation of the dataset has the front and back sensors swapped. The two tests that support this are [below](#error-in-the-documentation).

The full code is in [aa_arboles_2026.ipynb](aa_arboles_2026.ipynb) (the notebook is in Spanish).

## The dataset

The data was collected with a SCITOS G5 robot, which has 24 ultrasound sensors arranged in a circle around its waist. The robot went around the room following the wall clockwise for four full laps, taking 9 readings per second, up to a total of 5456 samples. At each instant, the distance measured by each sensor is recorded together with the movement the robot made, decided by its navigation algorithm. Therefore, the samples are not independent of each other: they are consecutive readings in time of the same route.

There are three datasets:

1. Readings from the 24 sensors
2. Readings from 4 simplified distances (front, left, right and back)
3. Readings from 2 simplified distances (front and left)

I chose the first one because it includes all the information collected by the robot. The tree has to predict the action of the robot:

| Action | Samples | Description |
|---|---|---|
| Move-Forward | 2205 | The robot moves forward |
| Sharp-Right-Turn | 2097 | 90º turn to the right |
| Slight-Right-Turn | 826 | Slight turn to the right, mainly used to correct the path |
| Slight-Left-Turn | 328 | Slight turn to the left, mainly used to correct the path |

There is no Sharp-Left-Turn because the robot always follows the walls clockwise.

## Data analysis

With 24 columns it is difficult to see what is happening in the scatter matrix, so I used the dataset with 4 distances:

![Scatter matrix of the 4 distances](images/scatter_matrix.png)

- Most of the values are in the interval [0, 2], except in right, where most of them are around 2. In front, left and back there are some readings of 5 m, which would be the maximum range of the sensor and are probably not real distances.
- In front-back, the blue points (Move-Forward) form a clear diagonal line with a negative slope: the more the robot moves forward, the more distance the back sensor detects and the less the front one does.
- During the sharp turns to the right (orange points), the front distance is usually very close to 1, because the robot only turns when it is very close to the wall, that is, when it reaches a corner.
- In left there are three vertical colour bands. Values close to 0 mean a slight turn to the right (red), values close to 0.5 mean moving forward (blue) and values close to 1 mean a slight turn to the left (green). We can deduce that the robot tries to keep a distance of 0.5 metres from the wall on its left.
- Most of the points form lines and arcs, mainly because they are continuous readings in time.

In the Pearson correlation of the 4 distances, front and back have a visible negative relation, and so do left and right, which makes physical sense.

![Correlation between the 4 distances](images/correlation_4.png)

With the 24 sensors, the closer to the diagonal, the higher the coefficient. Sensors that are close to each other detect similar distances, and those pointing to different areas are not related. The correlation in the corners is due to the circular arrangement of the sensors (US24 is next to US1).

![Correlation between the 24 sensors](images/correlation_24.png)

## Error in the documentation

The root of the first tree is the sensor US15, with a reference angle of 30º. According to the documentation, US1 is the front sensor and US13 the back one, so US15 would be at the back left of the robot. That makes no physical sense: a robot that is moving forward should not decide a sharp turn based on what it has behind it.

This led me to check the documentation against the data itself, with two different tests.

### Test 1: which sensors form each simplified distance?

The 4-sensor file is obtained from the 24-sensor one: each distance is the smallest reading of a group of sensors. To find out which group corresponds to each one, I calculate the minimum of several sensors in each row and compare it with the value in the 4-sensor file.

| Distance | Sensors | Rows that match |
|---|---|---|
| front | US11 to US15 | 100 % |
| right | US5 to US9 | 100 % |
| left | US18 to US20 | 100 % |
| back | US23 and US24 | 100 % |

The front of the robot is therefore around US13, and not at US1 as the documentation says.

The documentation also says that each distance covers a 60º arc. This is true for front and right, which use 5 sensors, but left only uses 3 and back only 2.

### Test 2: which way does the robot move?

The previous test shows that the documentation contradicts itself, but not which of its two statements is wrong. To solve this I use the movement of the robot: when it moves straight ahead, the objects in front of it get closer and the ones behind it get further away.

I keep only the instants in which the robot moves forward in two consecutive readings, and calculate the median change of each sensor. A negative bar means that the robot is getting closer to what that sensor sees, and a positive bar means that it is moving away.

![Median change of the distance of each sensor when moving forward](images/distance_change.png)

The most negative bars are those of the sensors around US13, and the most positive ones are those around US1. The robot moves towards where US13 points.

### Result

US13 is the front sensor, US1 the back one, US7 the right one and US19 the left one. The reference angles are correct if 0º is the front and positive angles go to the left. What is swapped in the documentation is the words front and back.

This is the corrected layout. The coloured areas are the 60º arcs described in the documentation:

<img src="robot_sensores.png" width="450" alt="Corrected layout of the sensors">

I have contacted one of the authors of the dataset, Guilherme de Alencar Barreto, by email to check whether this is a mistake. Until I get an answer, this is still my hypothesis. It does not affect the training of the trees, only how they are interpreted.

## Hyperparameters

The dataset is split into 75 % training and 25 % test, stratified by class. I studied each hyperparameter separately, with the mean of 20 random splits of the training set:

| Hyperparameter | What I saw |
|---|---|
| `min_samples_split` | Validation hardly changes. A high value reduces the complexity of the tree without affecting performance |
| `max_depth` | Very influential. Accuracy stops improving at around 7 |
| `min_samples_leaf` | Accuracy goes down as it increases, so it is better to keep it at 1 |
| `max_leaf_nodes` | Accuracy goes up considerably until 12 leaves, where it stops improving |
| `criterion` | Very similar: 0.9903 with gini and 0.9914 with entropy, which needs slightly fewer leaves |
| `class_weight` | `balanced` gives worse results, also for Slight-Left-Turn (0.9633 against 0.9773) |
| `ccp_alpha` | Up to 0.003 accuracy stays stable and the leaves go down to 13 |

| max_depth | max_leaf_nodes |
|---|---|
| ![Accuracy by max_depth](images/max_depth.png) | ![Accuracy by max_leaf_nodes](images/max_leaf_nodes.png) |

Then I used `GridSearchCV` with 10 folds to choose the best combination: `criterion=gini`, `max_depth=8`, `max_leaf_nodes=16`, `ccp_alpha=0.001`, `min_samples_split=2` and `min_samples_leaf=1`.

## Results

| | Base tree | Final tree | Tree with 2 distances |
|---|---|---|---|
| Training accuracy | 1.0 | 0.9961 | 1.0 |
| Test accuracy | 0.9941 | 0.9912 | 1.0 |
| Cross-validation (10 folds) | 0.9941 ± 0.0038 | 0.9939 ± 0.0048 | - |
| Depth | 9 | 7 | 3 |
| Leaves | 29 | 14 | 4 |

The base tree is slightly better than the final one, but the final one has half the leaves. Following Occam's razor, I keep the final tree because it is simpler and easier to interpret.

![Final tree](images/final_tree.png)

The final tree only makes 12 mistakes in the test set. 7 of them are between Move-Forward and the slight turns, and the other 5 are Sharp-Right-Turn samples predicted as another class. When it predicts Sharp-Right-Turn it is always right.

![Confusion matrix of the final tree](images/confusion_matrix.png)

### Which sensors does the tree use?

The final tree only uses 6 of the 24 sensors: US15, US19, US12, US20, US18 and US14. US12, US14 and US15 belong to the front, while US18, US19 and US20 are exactly the three sensors that form the left distance.

![Importance of each sensor](images/importance.png)

In US15 there is a threshold at around 0.9: to its left almost everything is Sharp-Right-Turn. In US19 there are two thresholds, which create three areas: less than 0.5 (wall very close) is Slight-Right-Turn, between 0.5 and 0.9 (correct distance) is Move-Forward, and more than 0.9 (wall far away) is Slight-Left-Turn.

![Classes by US15](images/us15.png)
![Classes by US19](images/us19.png)

To decide its movement, the robot only cares about what it has in front of it and the distance to the wall it is following, which is on its left.

### Tree with only 2 distances

To check this, I trained a basic tree, without adjusting any hyperparameter, with the dataset that only contains front and left. It gets an accuracy of 1.0 in training and test:

```
|--- front <= 0.90
|   |--- class: Sharp-Right-Turn
|--- front >  0.90
|   |--- left <= 0.49
|   |   |--- class: Slight-Right-Turn
|   |--- left >  0.49
|   |   |--- left <= 0.90
|   |   |   |--- class: Move-Forward
|   |   |--- left >  0.90
|   |   |   |--- class: Slight-Left-Turn
```

## Conclusions

Good treatment of the data matters more than adjusting the model. The simplified distances summarise in a single value what the 24-sensor tree has to rebuild by asking sensor by sensor. With the right attributes, a very simple tree solves the problem and can be read directly as a rule: if the wall is close in front, sharp turn to the right; if not, the direction is corrected according to the distance to the wall on the left.

The labels of the dataset were probably generated by an algorithm that decided using those same distances, and the thresholds found by the tree would be the ones used in that algorithm. This would explain the accuracy of 1.0: the tree recovers the rule used to label the data.

## How to run it

1. Install [Graphviz](https://graphviz.org/download/) and make sure that `dot` is in the PATH.
2. Install the libraries (I used Python 3.13):

   ```
   pip install -r requirements.txt
   ```

3. Download the dataset from [UCI](https://archive.ics.uci.edu/dataset/194/wall+following+robot+navigation+data) and unzip it next to the notebook, in a folder called `wall+following+robot+navigation+data`.
4. Open `aa_arboles_2026.ipynb` and run all the cells. The hyperparameter search took about 9 minutes on my computer.

## Dataset reference

Freire, A., Veloso, M. and Barreto, G. (2010). *Wall-Following Robot Navigation Data*. UCI Machine Learning Repository.
