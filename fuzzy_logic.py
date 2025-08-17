import numpy as np
import skfuzzy as fuzz
from skfuzzy import control as ctrl

def optim_traffic(input_car, input_motorbike):
    # Input variables
    num_motorbikes = ctrl.Antecedent(np.arange(0, 31, 1), 'num_motorbikes')
    num_cars = ctrl.Antecedent(np.arange(0, 11, 1), 'num_cars')

    # Output variable
    duration = ctrl.Consequent(np.arange(0, 61, 1), 'duration')

    # Membership functions for input and output variables
    num_motorbikes['low'] = fuzz.trimf(num_motorbikes.universe, [0, 0, 15])
    num_motorbikes['medium'] = fuzz.trimf(num_motorbikes.universe, [0, 15, 30])
    num_motorbikes['high'] = fuzz.trimf(num_motorbikes.universe, [15, 30, 30])

    num_cars['low'] = fuzz.trimf(num_cars.universe, [0, 0, 5])
    num_cars['medium'] = fuzz.trimf(num_cars.universe, [0, 5, 10])
    num_cars['high'] = fuzz.trimf(num_cars.universe, [5, 10, 10])

    duration['short'] = fuzz.trimf(duration.universe, [0, 0, 20])
    duration['medium'] = fuzz.trapmf(duration.universe, [10, 20, 40, 50])
    duration['long'] = fuzz.trimf(duration.universe, [40, 60, 60])

    # Rule base
    rule1 = ctrl.Rule(num_motorbikes['low'], duration['short'])
    rule2 = ctrl.Rule(num_motorbikes['medium'], duration['medium'])
    rule3 = ctrl.Rule(num_motorbikes['high'], duration['long'])
    rule4 = ctrl.Rule(num_cars['low'], duration['short'])
    rule5 = ctrl.Rule(num_cars['medium'], duration['medium'])
    rule6 = ctrl.Rule(num_cars['high'], duration['long'])
    rule7 = ctrl.Rule(num_motorbikes['low'] & num_cars['low'], duration['short'])
    rule8 = ctrl.Rule(num_motorbikes['low'] & num_cars['medium'], duration['medium'])
    rule9 = ctrl.Rule(num_motorbikes['low'] & num_cars['high'], duration['long'])
    rule10 = ctrl.Rule(num_motorbikes['medium'] & num_cars['low'], duration['medium'])
    rule11 = ctrl.Rule(num_motorbikes['medium'] & num_cars['medium'], duration['medium'])
    rule12 = ctrl.Rule(num_motorbikes['medium'] & num_cars['high'], duration['long'])
    rule13 = ctrl.Rule(num_motorbikes['high'] & num_cars['low'], duration['long'])
    rule14 = ctrl.Rule(num_motorbikes['high'] & num_cars['medium'], duration['long'])
    rule15 = ctrl.Rule(num_motorbikes['high'] & num_cars['high'], duration['long'])

    # Rule evaluation
    traffic_ctrl = ctrl.ControlSystem([rule1, rule2, rule3, rule4, rule5, rule6, rule7, rule8, rule9, rule10,
                                       rule11, rule12, rule13, rule14, rule15])
    traffic_duration = ctrl.ControlSystemSimulation(traffic_ctrl)

    # Set input values
    traffic_duration.input['num_cars'] = input_car
    traffic_duration.input['num_motorbikes'] = input_motorbike

    # Compute output value
    traffic_duration.compute()

    # Return final rounded output
    return np.round(traffic_duration.output['duration'], 2)
