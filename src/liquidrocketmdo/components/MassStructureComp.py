import numpy as np
import openmdao.api as om


class MassStructureComp(om.ExplicitComponent):
    """Estimate dry mass and inertias from simple pressure-vessel scaling laws."""

    def setup(self):
        # Geometry and propellant usage
        self.add_input('d_rocket', val=0.1, units='m')
        self.add_input('burn_time', val=10.0, units='s')
        self.add_input('mdot_ox', val=2.0, units='kg/s')
        self.add_input('mdot_fuel', val=1.0, units='kg/s')

        # Tank pressure model
        self.add_input('Pc', val=40.0, units='bar')
        self.add_input('tank_pressure_factor', val=1.2)

        # Material / structural assumptions
        self.add_input('material_density', val=2700.0, units='kg/m**3')
        self.add_input('allowable_stress', val=160e6, units='Pa')
        self.add_input('safety_factor', val=1.5)
        self.add_input('min_wall_thickness', val=1.0, units='mm')
        self.add_input('tank_volume_margin', val=1.1)

        # Layout / non-pressure masses
        self.add_input('intertank_length', val=0.2, units='m')
        self.add_input('aft_skirt_length', val=0.3, units='m')
        self.add_input('nose_length_factor', val=4.0)
        self.add_input('fixed_dry_mass', val=2.0, units='kg')
        self.add_input('engine_mass_fraction', val=0.10)

        # Outputs used by trajectory model
        self.add_output('m_dry', val=0.0, units='kg')
        self.add_output('inertia_xx', val=0.0, units='kg*m**2')
        self.add_output('inertia_yy', val=0.0, units='kg*m**2')
        self.add_output('inertia_zz', val=0.0, units='kg*m**2')
        self.add_output('tank_wall_thickness', val=0.0, units='m')
        self.add_output('rocket_length', val=0.0, units='m')

        self.declare_partials(of='*', wrt='*', method='fd', form='central', step_calc='rel', step=1e-6)

    def compute(self, inputs, outputs):
        rho_ox = 1220.0
        rho_fuel = 789.0

        radius = 0.5 * float(inputs['d_rocket'])
        burn_time = float(inputs['burn_time'])
        mdot_ox = float(inputs['mdot_ox'])
        mdot_fuel = float(inputs['mdot_fuel'])

        tank_volume_margin = float(inputs['tank_volume_margin'])
        vol_ox = mdot_ox * burn_time / rho_ox * tank_volume_margin
        vol_fuel = mdot_fuel * burn_time / rho_fuel * tank_volume_margin

        tank_area = np.pi * radius ** 2
        h_ox = vol_ox / tank_area
        h_fuel = vol_fuel / tank_area

        tank_pressure = float(inputs['Pc']) * 1e5 * float(inputs['tank_pressure_factor'])
        allowable_stress = float(inputs['allowable_stress'])
        safety_factor = float(inputs['safety_factor'])

        t_req = tank_pressure * radius * safety_factor / allowable_stress
        t_wall = max(t_req, float(inputs['min_wall_thickness']) * 1e-3)

        shell_rho = float(inputs['material_density'])
        area_ox = 2.0 * np.pi * radius * h_ox + 2.0 * np.pi * radius ** 2
        area_fuel = 2.0 * np.pi * radius * h_fuel + 2.0 * np.pi * radius ** 2

        m_ox_tank = shell_rho * t_wall * area_ox
        m_fuel_tank = shell_rho * t_wall * area_fuel

        intertank = float(inputs['intertank_length'])
        aft_skirt = float(inputs['aft_skirt_length'])
        nose_len = float(inputs['nose_length_factor']) * 2.0 * radius
        rocket_length = aft_skirt + h_ox + intertank + h_fuel + nose_len

        body_area = 2.0 * np.pi * radius * rocket_length
        m_body = shell_rho * t_wall * body_area

        prop_mass = burn_time * (mdot_ox + mdot_fuel)
        m_engine = float(inputs['engine_mass_fraction']) * prop_mass
        m_fixed = float(inputs['fixed_dry_mass'])

        m_dry = m_ox_tank + m_fuel_tank + m_body + m_engine + m_fixed

        inertia_zz = 0.5 * m_dry * radius ** 2
        inertia_xx = (1.0 / 12.0) * m_dry * (3.0 * radius ** 2 + rocket_length ** 2)

        outputs['m_dry'] = m_dry
        outputs['inertia_xx'] = inertia_xx
        outputs['inertia_yy'] = inertia_xx
        outputs['inertia_zz'] = inertia_zz
        outputs['tank_wall_thickness'] = t_wall
        outputs['rocket_length'] = rocket_length
