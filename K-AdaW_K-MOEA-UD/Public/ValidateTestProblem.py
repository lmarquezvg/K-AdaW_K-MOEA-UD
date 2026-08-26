"""
Validate test problem.
"""

def validateTestProblem(problem):
    """Returns True if a valid test problem is given, returns False otherwise"""
    valid_problems = ['DTLZ1', 
                      'DTLZ2', 
                      'DTLZ5', 
                      'DTLZ7', 
                      'DTLZ1_MINUS', 
                      'DTLZ2_MINUS', 
                      'DTLZ5_MINUS', 
                      'DTLZ7_MINUS', 
                      'WFG1', 
                      'WFG2', 
                      'WFG3', 
                      'WFG4', 
                      'WFG1_MINUS', 
                      'WFG2_MINUS', 
                      'WFG3_MINUS', 
                      'WFG4_MINUS', 
                      'RWA1', 
                      'RWA2', 
                      'RWA3', 
                      'RWA4', 
                      'RWA5', 
                      'RWA6', 
                      'RWA7', 
                      'RWA8', 
                      'RWA9', 
                      'RWA10']
    if problem in valid_problems:
        return True
    else:
        return False
