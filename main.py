import openmdao.api as om

from liquidrocketmdo.components import MassStructureComp, PropulsionComp, TrajectoryComp

def build_problem():
    # ------------------------------
    # 1) Instantiate Problem
    # ------------------------------
    prob = om.Problem()
    model = prob.model = om.Group()

    # ------------------------------
    # 2) IVC: baseline inputs
    # ------------------------------

    ivc = om.IndepVarComp()

    # Propulsion / nozzle
    ivc.add_output('Pc', 40.0, units='bar') # bar
    ivc.add_output('eps', 6.4) # -
    ivc.add_output('MR',  5.6) # -
    ivc.add_output('throat_diam', 12, units='mm') # m
    ivc.add_output('Pamb', 1.01325, units='bar') # bar
    ivc.add_output('burn_time', 12.0, units='s') # s

    # Trajectory
    ivc.add_output('d_rocket', 85, units='mm')

    # Mass / structure assumptions (simple thin-wall model)
    ivc.add_output('tank_pressure_factor', 1.2)
    ivc.add_output('material_density', 2700.0, units='kg/m**3')
    ivc.add_output('allowable_stress', 160e6, units='Pa')
    ivc.add_output('safety_factor', 1.5)
    ivc.add_output('min_wall_thickness', 1.0, units='mm')
    ivc.add_output('tank_volume_margin', 1.1)
    ivc.add_output('intertank_length', 0.2, units='m')
    ivc.add_output('aft_skirt_length', 0.3, units='m')
    ivc.add_output('nose_length_factor', 4.0)
    ivc.add_output('fixed_dry_mass', 2.0, units='kg')
    ivc.add_output('engine_mass_fraction', 0.10)

    model.add_subsystem('ivc', ivc, promotes=['*'])

    # ------------------------------
    # 3) Subsystems & wiring
    # ------------------------------

    # 3.1 Propulsion
    model.add_subsystem('prop', PropulsionComp(),
                        promotes_inputs=['Pc', 'eps', 'MR', 'throat_diam', 'Pamb', 'burn_time'],
                        promotes_outputs=['*'])


    # 3.2 Mass/Structure
    model.add_subsystem(
        'mass_struct',
        MassStructureComp(),
        promotes_inputs=['*'],
        promotes_outputs=['m_dry', 'inertia_xx', 'inertia_yy', 'inertia_zz', 'tank_wall_thickness', 'rocket_length'],
    )

    # 3.3 Trajectory
    model.add_subsystem(
        'traj',
        TrajectoryComp(),
        promotes_inputs=['*'],
        promotes_outputs=['*'],
    )

    # Global derivatives
    model.approx_totals(method='fd')

    return prob

def print_parameters(prob):
    # Printing
    def g(name):
        val = prob.get_val(name)
        try:
            return float(val[0])
        except Exception:
            return val

    print("------ Inputs ------")
    print("Pc [bar]           :", g("Pc"))
    print("eps [-]            :", g("eps"))
    print("MR [-]             :", g("MR"))
    print("throat_diam [m]    :", g("throat_diam"))
    print("Pamb [bar]         :", g("Pamb"))
    print("burn_time [s]      :", g('burn_time'))

    print("------ Propulsion Outputs ------")
    print("SL Isp [s]        :", g('SL_Isp'))
    print("CF [-]            :", g('Cf'))
    print("cstar [m/s]       :", g('cstar'))
    print("At   [m2]         :", g('At'))
    print("Ae [m2]           :", g('Ae'))
    print("Thrust [N]        :", g('thrust'))
    print("mdot_total [kg/s] :", g('mdot_total'))
    print("mdot_ox [kg/s]    :", g('mdot_ox'))
    print("mdot_fuel [kg/s]  :", g('mdot_fuel'))
    print("prop_mass [kg]    :", g('prop_mass'))
    print("prop_ox [kg]      :", g('prop_ox'))
    print("prop_fuel [kg]    :", g('prop_fuel'))

    print("------ Trajectory Outputs ------")
    print("Apogee [m]        :", g('apogee'))
    print("t_apogee [s]      :", g('t_apogee'))
    print("v_rail_exit [m/s] :", g('v_rail_exit'))
    print("max_q [Pa]        :", g('max_q'))
    print("Min SM [-]        :", g('min_static_margin'))
    print("Max SM [-]        :", g('max_static_margin'))
    print("Dry Mass [kg]     :", g('m_dry'))
    print("Ixx [kg m2]       :", g('inertia_xx'))
    print("Iyy [kg m2]       :", g('inertia_yy'))
    print("Izz [kg m2]       :", g('inertia_zz'))
    print("Tank wall [m]     :", g('tank_wall_thickness'))
    print("Rocket length [m] :", g('rocket_length'))
    print("Wet Mass [kg]     :", g('starting_mass'))

if __name__ == "__main__":
    prob = build_problem()
    model = prob.model

    # Define Objective
    model.add_objective('starting_mass', scaler=1.0)
    model.add_design_var('eps', lower=5, upper=8)
    model.add_design_var('MR', lower=1, upper=10)
    model.add_design_var('burn_time', lower=1, upper=20)

    model.add_constraint('apogee', lower=9000)
    model.add_constraint('v_rail_exit', lower=30)


    # Driver (set BEFORE setup)
    prob.driver = om.ScipyOptimizeDriver()
    prob.driver.options['optimizer'] = 'SLSQP'
    prob.driver.options['tol'] = 1e-6
    prob.driver.options['maxiter'] = 20
    prob.driver.options['disp'] = True
    prob.set_solver_print(2)

    model.approx_totals(method='fd', form='central', step_calc='rel', step=1e-2)

    # Setup, then execute
    prob.setup()

    prob.run_model()

    print("Baseline:")
    print_parameters(prob)

    prob.run_driver()

    print("Optimized:")
    print_parameters(prob)
