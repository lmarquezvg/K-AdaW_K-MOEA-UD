"""
Validate objectives.
"""

def validateObjectives(problem, m):
    """Validates objectives per problem"""
    two_objectives = ['IMOP1', 'IMOP2', 'IMOP3', 'RWA1']
    three_objectives = ['IMOP4', 'IMOP5', 'IMOP6', 'IMOP7', 'IMOP8', 'VNT1', 'VNT2', 'VNT3', 'RWA2', 'RWA3', 'RWA4', 'RWA5', 'RWA6', 'RWA7']
    four_objectives = ['RWA8']
    five_objectives = ['RWA9']
    seven_objectives = ['RWA10']
    if problem in two_objectives:
        return 2
    elif problem in three_objectives:
        return 3
    elif problem in four_objectives:
        return 4
    elif problem in five_objectives:
        return 5
    elif problem in seven_objectives:
        return 7
    else:
        return m
