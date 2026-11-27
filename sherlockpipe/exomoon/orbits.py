"""Moon orbit dynamics: semi-major axes, Hill, Domingos and Roche limits, periods, moon
transit times and offsets, and the search hypotheses.
"""
import logging
import math
import warnings
import batman
import numpy as np
from sherlockpipe.system_stability.mr_forecast import MrForecast
from sherlockpipe.exomoon.constants import AU_TO_M, AU_TO_RSUN, EARTH_DENSITY, G, M_earth_to_M_sun, Msolar_to_kg, R_earth_to_R_sun


MOON_MASS_FORECAST_SEED = 0


_moon_mass_cache = {}


def forecast_moon_mass(radius, max_density):
    """Return a realistic mass in Earth masses for a moon of the given radius in Earth radii.

    The median of the Chen & Kipping (2017) mass-radius forecast, capped at the mass of a body of
    that radius at max_density in g/cm3. The forecast uses a fixed seed and the global numpy random
    state is restored. A radius outside the forecaster range falls back to the density cap.
    """
    cap = max_density / EARTH_DENSITY * radius ** 3
    key = float(radius)
    if key not in _moon_mass_cache:
        state = np.random.get_state()
        try:
            np.random.seed(MOON_MASS_FORECAST_SEED)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", DeprecationWarning)
                forecast = MrForecast.Rstat2M(key, 1e-3 * key)
        finally:
            np.random.set_state(state)
        _moon_mass_cache[key] = None if forecast is None else float(forecast[0])
    forecast = _moon_mass_cache[key]
    return cap if forecast is None else min(forecast, cap)


class SearchInput:
    """Container for moon search input parameters.

        EMLS searches coplanar, circular moon orbits (audit item G12): only the moon period and its
        phase at the reference epoch vary. The sense does not enter the transit times or durations (a
        retrograde moon at alpha has the sky x of a prograde one at alpha + pi).
    """
    def __init__(self, moon_period, moon_alpha, min_radius, impact_param,
                 moon_max_orbit_transit_duration, moon_transit_duration, moon_orbit_transit_duration,
                 half_moon_transit_duration, half_moon_orbit_transit_duration, half_moon_max_orbit_transit_duration) -> None:
        """Initialize search input parameters for a single moon search scenario.

        Parameters
        ----------
        moon_period : float
            Moon orbital period in days.
        moon_alpha : float
            Moon initial orbital phase in radians.
        min_radius : float
            Minimum moon radius in Earth radii.
        impact_param : float
            Impact parameter.
        moon_max_orbit_transit_duration : float
            Maximum moon orbit transit duration in days.
        moon_transit_duration : float
            Moon transit duration in days.
        moon_orbit_transit_duration : float
            Moon orbit transit duration in days.
        half_moon_transit_duration : float
            Half the moon transit duration in days.
        half_moon_orbit_transit_duration : float
            Half the moon orbit transit duration in days.
        half_moon_max_orbit_transit_duration : float
            Half the maximum moon orbit transit duration in days.
        """
        self.moon_period = moon_period
        self.moon_alpha = moon_alpha
        self.min_radius = min_radius
        self.impact_param = impact_param
        self.moon_max_orbit_transit_duration = moon_max_orbit_transit_duration
        self.moon_transit_duration = moon_transit_duration
        self.moon_orbit_transit_duration = moon_orbit_transit_duration
        self.half_moon_transit_duration = half_moon_transit_duration
        self.half_moon_orbit_transit_duration = half_moon_orbit_transit_duration
        self.half_moon_max_orbit_transit_duration = half_moon_max_orbit_transit_duration


class MoonOrbits:
    """Moon orbit dynamics: semi-major axes, Hill, Domingos and Roche limits, periods, moon
    transit times and offsets, and the search hypotheses.
    """

    @staticmethod
    def compute_semimajor_axis(major_mass, minor_period):
        """Compute the semimajor axis from mass and orbital period.

        Parameters
        ----------
        major_mass : float
            Mass of the central body in solar masses.
        minor_period : float
            Orbital period in days.

        Returns
        -------
        float
            Semimajor axis in AU.
        """
        period_seconds = minor_period * 24. * 3600.
        mass_kg = major_mass * Msolar_to_kg
        a1 = (G * mass_kg * period_seconds ** 2 / 4. / (np.pi ** 2)) ** (1. / 3.)
        return a1 / AU_TO_M

    @staticmethod
    def compute_roche_period(moon_density):
        """Compute the Roche limit orbital period for a given moon density.

        Parameters
        ----------
        moon_density : float
            Moon density in g/cm^3.

        Returns
        -------
        float
            Roche limit period in days.
        """
        return np.sqrt((3 * np.pi) / (G * moon_density * 1000)) * 2.44 ** (3 / 2) / 3600 / 24

    @classmethod
    def compute_min_moon_period(cls, moon_density, planet_mass, planet_radius, max_moon_radius):
        """Return the shortest moon period that is outside both the Roche limit and the planet.

        Parameters
        ----------
        moon_density : float
            Moon density in g/cm^3.
        planet_mass : float
            Planet mass in Earth masses.
        planet_radius : float
            Planet radius in Earth radii.
        max_moon_radius : float
            Largest moon radius searched in Earth radii.

        Returns
        -------
        float
            Minimum moon period in days.
        """
        contact_au = (planet_radius + max_moon_radius) * R_earth_to_R_sun / AU_TO_RSUN
        contact_period = cls.au_to_period(planet_mass * M_earth_to_M_sun, contact_au)
        return max(cls.compute_roche_period(moon_density), contact_period)

    @staticmethod
    def compute_roche_radius(planet_radius, planet_mass, moon_density):
        """Return the fluid Roche limit in the units of planet_radius.

        Parameters
        ----------
        planet_radius : float
            Planet radius in Earth radii.
        planet_mass : float
            Planet mass in Earth masses.
        moon_density : float
            Moon density in g/cm^3.

        Returns
        -------
        float
            Roche radius in Earth radii.
        """
        planet_density = EARTH_DENSITY * planet_mass / planet_radius ** 3
        return 2.44 * planet_radius * (planet_density / moon_density) ** (1 / 3)

    @staticmethod
    def compute_hill_radius(major_mass, minor_mass, semimajor_axis, eccentricity=0):
        """
        :param major_mass: The main body mass
        :param minor_mass: The minor body mass
        :param semimajor_axis: The minor body semimajor axis in AU.
        :param eccentricity: the planet eccentricity
        :return: the hill radius of the minor body in the same units than the semimajor_axis
        """
        return semimajor_axis * (1 - eccentricity) * ((minor_mass / (3 * major_mass)) ** (1 / 3))

    # Domingos, Winter & Yokoyama (2006), circular moon orbits: a_max = 0.4895 (1 - 1.0305 e_p) r_H
    # prograde and 0.9309 (1 - 1.0764 e_p) r_H retrograde, with r_H without the (1 - e_p) factor, as
    # quoted by Rosario-Franco et al. (2020, Table 1) and Heller et al. (2014).
    DOMINGOS_PROGRADE = (0.4895, 1.0305)
    DOMINGOS_RETROGRADE = (0.9309, 1.0764)

    @classmethod
    def max_moon_semimajor_axis(cls, star_mass, planet_mass, planet_semimajor_axis, planet_ecc=0.0,
                                retrograde=False):
        """Return the widest stable moon orbit in AU (audit items G5, G6).

        a_max = 0.4895 (1 - 1.0305 e_p) r_H for a prograde moon and 0.9309 (1 - 1.0764 e_p) r_H for
        a retrograde one (Domingos et al. 2006), with the Hill radius of a circular orbit, so the
        eccentricity is counted once: 0.49 r_H prograde for a circular planet orbit and 0.34 r_H
        at e_p = 0.3.

        Parameters
        ----------
        star_mass, planet_mass : float
            Masses in solar masses.
        planet_semimajor_axis : float
            Planet semi-major axis in AU.
        planet_ecc : float, optional
            Planet eccentricity, default 0.
        retrograde : bool, optional
            Return the retrograde limit instead of the prograde one, default False.

        Returns
        -------
        float
            Semi-major axis in AU.
        """
        coefficient, slope = cls.DOMINGOS_RETROGRADE if retrograde else cls.DOMINGOS_PROGRADE
        factor = coefficient * (1 - slope * planet_ecc)
        if not factor > 0:
            raise ValueError(f"No stable {'retrograde' if retrograde else 'prograde'} moon orbit for a planet "
                             f"eccentricity of {planet_ecc}")
        return factor * cls.compute_hill_radius(star_mass, planet_mass, planet_semimajor_axis)

    def check_model_validity(self):
        """Log where the screening moon model stops holding (audit items G3, G4, G14, G16).

        The moon model is coplanar and circular, with no sense of rotation (the sky x of a retrograde
        moon at alpha is that of a prograde one at alpha + pi), a planet-only (not barycentric) moon
        orbit and no mutual planet-moon events. With moon_motion off (the frozen paper model) the moon
        phase is also frozen at the planet mid-transit, with one transit duration; with moon_motion on
        the moon keeps moving (`moon_crossing_offsets`) and epsilon below only describes how far the
        frozen model would be off. A photodynamical fit (Pandora) should confirm and refine a
        candidate. This logs, for the widest searched moons:

        - epsilon = tau v_m / (v_p T), the scale of the timing and duration errors in units of the
          planet duration T (G3, G4): small up to Neptune mass, about 0.5 for wide moons of
          Jupiter at 300 d, where the audit measured median timing errors of 0.15-0.19 T;
        - q = M_m / M_p for the Chen & Kipping mass of the largest searched radius (G14): the
          offsets are off by 1 - (1 + q)^(-2/3), negligible below q = 0.01.

        Sets model_validity to {"epsilon", "q", "offset_error"}.
        """
        planet_mass = np.max(self.planet_mass_grid)
        mass = planet_mass * M_earth_to_M_sun
        widest = self.max_moon_period(planet_mass)
        moon_a = self.compute_semimajor_axis(mass, widest)
        tau = self.moon_offset(moon_a)
        speed_ratio = 2 * np.pi * moon_a * AU_TO_RSUN / widest / self.planet_speed()
        epsilon = float(tau * speed_ratio / self.planet_duration)
        q = forecast_moon_mass(self.max_radius, self.max_moon_density) / planet_mass
        offset_error = float(1 - (1 + q) ** (-2 / 3))
        self.model_validity = {"epsilon": epsilon, "q": float(q), "offset_error": offset_error}
        if epsilon > 0.1 and getattr(self, "moon_motion", False):
            logging.info("Moon timing model: for the widest searched moons (P = %.2f d) the moon moves during the "
                         "planet-moon offset by up to about %.2f planet durations (tau v_m / (v_p T), audit items G3, "
                         "G4); moon_motion follows it", widest, epsilon)
        elif epsilon > 0.1:
            logging.warning("Moon timing model: for the widest searched moons (P = %.2f d) the moon moves during the "
                            "planet-moon offset, so moon transit times and durations can be off by up to about %.2f "
                            "planet durations (tau v_m / (v_p T), audit items G3, G4). Confirm candidates with a "
                            "photodynamical fit", widest, epsilon)
        else:
            logging.info("Moon timing model valid for the searched moons: tau v_m / (v_p T) = %.3f", epsilon)
        if q > 0.01:
            logging.warning("The largest searched moons have q = M_m / M_p = %.3f (Chen & Kipping mass), so the "
                            "planet-only moon orbit puts their offsets %.1f%% too far (audit item G14)", q,
                            offset_error * 100)

    def assess_planet_overlap(self, moon_t0s, half_orbit_duration, half_moon_duration):
        """Measure how much the best moon window sits on the planet transit (audit item G17).

        Sets planet_overlap_fraction, the share of epochs whose moon window overlaps the planet
        transit at all, planet_overlap_mean, the mean fraction of the moon window inside it, best_tau, the largest moon offset of the best period, and
        period_constrained, False when that offset is below T/4: then the moon window barely
        moves between periods, the signal rests on the planet subtraction, and the period is not
        constrained by the data even if the dip is detected.
        """
        overlaps = []
        for t0, moon_t0 in zip(self.bary_t0s, moon_t0s):
            start = max(moon_t0 - half_moon_duration, t0 - self.planet_duration / 2)
            end = min(moon_t0 + half_moon_duration, t0 + self.planet_duration / 2)
            overlaps.append(max(0.0, end - start) / (2 * half_moon_duration) if half_moon_duration > 0 else 1.0)
        self.planet_overlap_fraction = float(np.mean(np.array(overlaps) > 0)) if overlaps else None
        self.planet_overlap_mean = float(np.mean(overlaps)) if overlaps else None
        self.best_tau = float(half_orbit_duration - half_moon_duration)
        self.period_constrained = bool(self.best_tau >= self.planet_duration / 4)
        logging.log(logging.INFO if self.period_constrained else logging.WARNING,
                    "Best moon window: overlaps the planet transit in %.0f%% of the epochs (%.0f%% of the window on "
                    "average), offset up to %.3f d (T14 %.3f d)%s", 100 * (self.planet_overlap_fraction or 0),
                    100 * (self.planet_overlap_mean or 0), self.best_tau, self.planet_duration,
                    "" if self.period_constrained else "; below T14/4, so the period is not constrained by the "
                    "data and the signal rests on the planet subtraction (audit item G17)")

    SPEED_MISMATCH = 0.1

    def conjunction_time_factor(self):
        """Return sqrt(1 - e^2) / (1 + e sin w), the transit-time scale of an eccentric planet orbit (audit item G11).

        The planet moves faster than on a circular orbit by the inverse of this factor at
        conjunction, so the moon transit duration and the moon offset a_m / v_p scale with it.
        """
        ecc = self.planet_ecc or 0.0
        return float(np.sqrt(1 - ecc ** 2) / (1 + ecc * np.sin(np.deg2rad(self.planet_arg_periastron or 0.0))))

    def planet_speed(self):
        """Return the planet speed across the star at mid-transit, in solar radii per day.

        It comes from the input (catalog) transit fit: the planet crosses the chord
        2 R* sqrt((1 + Rp/R*)^2 - b^2) in the transit duration T14. With a search duration
        (duration_from_fit False) the fold fit's T14 and b are used once it has run. That speed is what the
        catalog fit measured, whatever the eccentricity, while 2 pi a / P times
        `conjunction_time_factor` needs e and w, which catalogs rarely fit. If the inputs give no
        chord or duration, the Keplerian speed with e and w is used instead.
        """
        k = self.planet_radius * R_earth_to_R_sun / self.star_radius
        if self.duration_from_fit:
            b, duration = self.catalog_impact_param or 0.0, self.catalog_planet_duration
        elif self.planet_a_over_rstar is not None:
            # A search duration is no T14: after the fold fit, its T14 and b measure the speed.
            b, duration = self.planet_impact_param or 0.0, self.planet_duration
            k = self.planet_rp_over_rstar or k
        else:
            return self.keplerian_planet_speed()
        chord_sq = (1 + k) ** 2 - b ** 2
        if duration is not None and duration > 0 and chord_sq > 0:
            return 2 * self.star_radius * np.sqrt(chord_sq) / duration
        return self.keplerian_planet_speed()

    def keplerian_planet_speed(self):
        """Return 2 pi a / P over `conjunction_time_factor`, the speed the input a, e and w imply, in R_sun per day."""
        return 2 * np.pi * self.planet_semimajor_axis * AU_TO_RSUN / self.planet_period / \
            self.conjunction_time_factor()

    def moon_offset(self, moon_semimajor_axis):
        """Return the largest moon-planet transit time offset a_m / v_p in days, a_m in AU."""
        return moon_semimajor_axis * AU_TO_RSUN / self.planet_speed()

    def log_planet_speed(self):
        """Log the planet speed from the transit duration and how far the input a, e and w are from it."""
        if self._speed_logged:
            return
        self._speed_logged = True
        speed, keplerian = self.planet_speed(), self.keplerian_planet_speed()
        ratio = keplerian / speed
        level = logging.WARNING if abs(ratio - 1) > self.SPEED_MISMATCH else logging.INFO
        if self.duration_from_fit:
            source = "the input T14 %.4f d and b %.3f" % (self.catalog_planet_duration, self.catalog_impact_param or 0.0)
        elif self.planet_a_over_rstar is not None:
            source = "the fold-fitted T14 %.4f d and b %.3f (the input duration is a search duration)" % (
                self.planet_duration, self.planet_impact_param or 0.0)
        else:
            source = "2 pi a / P with e and w until the fold fit (the input duration is a search duration)"
        logging.log(level, "Planet speed across the star from %s: %.3f R_sun/d; the input a, e = %.2f and w = %.0f deg "
                    "imply %.3f R_sun/d (ratio %.2f)%s. Moon offsets a_m / v_p use the transit speed", source, speed,
                    self.planet_ecc or 0.0, self.planet_arg_periastron or 0.0, keplerian, ratio,
                    ", so the input eccentricity or periastron does not match the transit" if level == logging.WARNING
                    else "")

    def injection_a_over_rstar(self):
        """Return the a / R* for the Pandora injection, so that its planet crosses the star at `planet_speed`.

        Pandora moves the planet at 2 pi a / P over `conjunction_time_factor` at conjunction (same e and w
        convention), so a = v_p P ctf / (2 pi) gives the injected planet the input T14 and b, and the
        injected moon the offsets a_m / v_p that the search assumes. With the input a, e and w the injected
        moon would orbit a planet faster or slower than the one in the light curve. Without a transit speed
        (no chord or duration) this is the input a.
        """
        input_a = self.planet_semimajor_axis * AU_TO_RSUN / self.star_radius
        a_over_rstar = self.planet_speed() / self.star_radius * self.planet_period * \
            self.conjunction_time_factor() / (2 * np.pi)
        ratio = a_over_rstar / input_a
        level = logging.WARNING if abs(ratio - 1) > self.SPEED_MISMATCH else logging.INFO
        logging.log(level, "Pandora injection a/R* %.2f from the transit planet speed; the input a gives %.2f "
                    "(ratio %.2f)%s", a_over_rstar, input_a, ratio,
                    ", so the input a, e or w does not match the transit" if level == logging.WARNING else "")
        return float(a_over_rstar)

    def max_moon_period(self, planet_mass):
        """Return the period in days of the widest stable moon orbit searched for a planet mass in Earth masses.

        It is the retrograde limit when `search_retrograde` is set (the default of the search), the
        prograde one otherwise.
        """
        mass = planet_mass * M_earth_to_M_sun
        return self.au_to_period(mass, self.max_moon_semimajor_axis(
            self.star_mass, mass, self.planet_semimajor_axis, self.planet_ecc,
            retrograde=getattr(self, 'search_retrograde', False)))

    @staticmethod
    def au_to_period(mass, au):
        """
        Calculates the orbital period for the semi-major axis assuming a circular orbit.
        :param mass: the stellar mass
        :param au: the semi-major axis in astronomical units.
        :return: the period in days
        """
        mass_kg = mass * Msolar_to_kg
        a = au * AU_TO_M
        return ((a ** 3) * 4 * (np.pi ** 2) / G / mass_kg) ** (1. / 2.) / 3600 / 24

    @classmethod
    def min_period_for_orbit_duration(cls, star_radius, planet_semimajor_axis,
                                      planet_period, planet_mass,
                                      orbit_duration_days, impact_parameter=0, moon_radius=0):
        """Minimum moon period with orbit transit duration >= orbit_duration_days.

        Inverts `compute_moon_orbit_transit_duration`: the span is twice the maximum
        offset a_m / v_p plus one moon transit, so a_m = (D - T_moon) * pi * a_p / P_p.

        Parameters
        ----------
        star_radius : float
            Stellar radius in solar radii.
        planet_semimajor_axis : float
            Planet semi-major axis in solar radii (a/R_star).
        planet_period : float
            Planet orbital period in days.
        planet_mass : float
            Planet mass in solar masses.
        orbit_duration_days : float
            Desired minimum moon orbit transit duration in days.
        impact_parameter : float, optional
            Planet impact parameter, default 0.
        moon_radius : float, optional
            Moon radius in solar radii, default 0.

        Returns
        -------
        float
            Minimum moon orbital period in days. Returns 0 when the moon transit alone
            already covers orbit_duration_days.
        """
        planet_a_rsun = planet_semimajor_axis * star_radius
        moon_transit = cls.compute_transit_duration(star_radius, planet_a_rsun, planet_period,
                                                                    moon_radius, impact_parameter)
        a_moon_rsun = (orbit_duration_days - moon_transit) * np.pi * planet_a_rsun / planet_period
        if a_moon_rsun <= 0:
            return 0.0
        return cls.au_to_period(planet_mass, a_moon_rsun / AU_TO_RSUN)

    @staticmethod
    def compute_transit_duration(star_radius,
                                 transiting_body_semimajor_axis, transit_period, transiting_body_radius,
                                 impact_parameter=0):
        """

        :param star_radius: star radius
        :param transiting_body_semimajor_axis: orbit semimajor axis
        :param transit_period: in days
        :param transiting_body_radius: transiting body radius
        :param impact_parameter:
        :return:
        """
        argument = (
            np.sqrt(max(0, (star_radius + transiting_body_radius) ** 2
                        - (impact_parameter * star_radius) ** 2))
            / transiting_body_semimajor_axis
        )
        argument = np.clip(argument, -1.0, 1.0)
        return transit_period / np.pi * np.arcsin(argument)

    @staticmethod
    def compute_max_moon_offset(moon_semimajor_axis, planet_semimajor_axis, planet_period):
        """Return the largest time offset between the moon and planet transits.

        At greatest elongation the moon sits a_m ahead of or behind the planet along its
        path, so it crosses the star a_m / v_p earlier or later, whatever the impact
        parameter. v_p = 2 pi a_p / P_p is the circular planet velocity.

        Parameters
        ----------
        moon_semimajor_axis : float
            Moon semimajor axis, in the same length unit as planet_semimajor_axis.
        planet_semimajor_axis : float
            Planet semimajor axis.
        planet_period : float
            Planet period in days.

        Returns
        -------
        float
            Maximum offset in days.
        """
        return moon_semimajor_axis * planet_period / (2 * np.pi * planet_semimajor_axis)

    @classmethod
    def compute_moon_orbit_transit_duration(cls, star_radius, planet_semimajor_axis, planet_period, moon_semimajor_axis,
                                            moon_radius, impact_parameter=0, transit_semimajor_axis=None):
        """Return the time span that moon transits can cover around the planet transit.

        It is twice the maximum offset plus one moon transit, so half of it minus half
        a moon transit gives back the maximum offset (see `compute_moon_ts`).

        Parameters
        ----------
        star_radius : float
            Stellar radius in solar radii.
        planet_semimajor_axis : float
            Planet semimajor axis in solar radii.
        planet_period : float
            Planet period in days.
        moon_semimajor_axis : float
            Moon semimajor axis in solar radii.
        moon_radius : float
            Moon radius in solar radii.
        impact_parameter : float, optional
            Planet impact parameter, default 0.
        transit_semimajor_axis : float, optional
            Semi-major axis in solar radii for the moon transit duration, such as the fitted
            a/R* times R*. Defaults to planet_semimajor_axis, which always sets the offset.

        Returns
        -------
        float
            Duration in days.
        """
        moon_transit_duration = cls.compute_transit_duration(
            star_radius, planet_semimajor_axis if transit_semimajor_axis is None else transit_semimajor_axis,
            planet_period, moon_radius, impact_parameter)
        max_offset = cls.compute_max_moon_offset(moon_semimajor_axis, planet_semimajor_axis,
                                                                 planet_period)
        return 2 * max_offset + moon_transit_duration

    @staticmethod
    def compute_moon_period_grid(min, max, mode="lin", samples=10000):
        """Generate a grid of moon orbital periods.

        Parameters
        ----------
        min : float
            Minimum period in days.
        max : float
            Maximum period in days.
        mode : str, optional
            Grid spacing mode, "lin" or "log", default "lin".
        samples : int, optional
            Number of grid samples, default 10000.

        Returns
        -------
        numpy.ndarray
            Array of period values.
        """
        if min >= max:
            raise ValueError(f"No valid moon period range: minimum {min} d is not below maximum {max} d")
        if "log" == mode:
            return np.logspace(math.log(min, 10), math.log(max, 10), samples, base=10)
        else:
            return np.linspace(min, max, samples)

    # Adaptive grid (adaptive_grid True, see `adaptive_moon_grid`).
    GRID_DLNP_MAX = 0.01
    GRID_MIN_PHASES = 4
    GRID_MAX_PHASES = 64
    GRID_FINE_SAMPLES = 20001

    @staticmethod
    def adaptive_moon_grid(min_period, max_period, tau, duration, span, tolerance=0.25, moon_motion=True,
                           dlnp_max=0.01, min_phases=4, max_phases=64, min_periods=31, fine_samples=20001):
        """Return the moon period and phase grid that the physical scenario needs.

        A hypothesis (P, alpha) puts the moon at Delta_e = tau cos(alpha + 2 pi (T_e - t0) / P) from
        the planet at epoch e, tau = a_m / v_p. Two neighbouring hypotheses differ only when they move
        the moon by a sizeable part of its transit duration D, so the grid keeps the nearest point,
        half a step away, within tolerance x D in the worst epoch:

        - phase: dalpha <= 2 tolerance D / tau, i.e. at least pi tau / (tolerance D) phases;
        - period: dlnP <= 2 tolerance D P / (2 pi tau T), T the span of the epochs;
        - when 2 tau <= tolerance D the moon never leaves the planet by more than tolerance D: one
          phase is enough and the period step is dlnp_max, which follows the slow change of tau.

        With moon_motion the moon transit can be shorter than D: by 1 / (1 + 2 pi tau / P) at most
        (the moon moving with the planet at its orbital speed 2 pi a_m / P), and never below D - 2 tau
        (the moon moves at most 2 a_m with respect to the planet, which matters when its orbit is
        shorter than the transit). That shortest duration is used, so the criterion is conservative. The period step is never above dlnp_max,
        and the grid keeps min_periods periods at least (the running median of the spectra).

        The phase grid is one rectangle of N = 2^k phases (the largest need, between min_phases and
        max_phases); each period evaluates a subset of it with an even stride, 2^j phases (1 where
        the moon is unresolvable, else between min_phases and N), the smallest that meets the need.

        Parameters
        ----------
        min_period, max_period : float
            Moon period range in days, kept as the first and last grid points.
        tau : callable
            tau(periods) -> largest moon offset a_m / v_p in days, vectorised.
        duration : float
            Moon transit duration D at the planet speed, days.
        span : float
            Time between the first and the last epoch with data, days.
        tolerance : float, optional
            Largest moon shift, as a fraction of D, that the nearest grid point may leave.

        Returns
        -------
        tuple
            (period_grid, alpha_grid, phase_counts, info): the phases evaluated at each period
            are alpha_grid[::len(alpha_grid) // phase_counts[j]].
        """
        if min_period >= max_period:
            raise ValueError(f"No valid moon period range: minimum {min_period} d is not below maximum {max_period} d")
        if not tolerance > 0:
            raise ValueError(f"grid_tolerance must be positive, got {tolerance}")

        def need(periods):
            periods = np.asarray(periods, dtype=float)
            taus = np.asarray(tau(periods), dtype=float)
            shortest = np.maximum(duration / (1 + 2 * np.pi * taus / periods), duration - 2 * taus) if moon_motion \
                else np.full(len(periods), duration)
            resolvable = 2 * taus > tolerance * shortest
            with np.errstate(divide="ignore", invalid="ignore"):
                dlnp = np.where(resolvable & (span > 0), 2 * tolerance * shortest * periods / (2 * np.pi * taus * span),
                                np.inf)
                phases = np.where(resolvable, np.ceil(np.pi * taus / (tolerance * shortest)), 1)
            return taus, shortest, resolvable, np.minimum(dlnp, dlnp_max), phases

        ln_fine = np.linspace(np.log(min_period), np.log(max_period), fine_samples)
        _, _, _, step, _ = need(np.exp(ln_fine))
        # Steps needed up to each fine point; the larger of the two ends of each cell keeps the step
        # below the need where it changes fast (the edge of the unresolvable regime).
        inverse = 1 / step
        cumulative = np.concatenate([[0.0], np.cumsum(np.maximum(inverse[1:], inverse[:-1]) * np.diff(ln_fine))])
        steps = max(int(np.ceil(cumulative[-1] - 1e-9)), min_periods - 1, 1)
        period_grid = np.exp(np.interp(np.linspace(0, cumulative[-1], steps + 1), cumulative, ln_fine))
        period_grid[0], period_grid[-1] = min_period, max_period
        taus, shortest, resolvable, _, phases = need(period_grid)
        pow2 = lambda n: 2 ** np.ceil(np.log2(np.maximum(n, 1))).astype(int)
        largest_need = int(np.max(phases))
        size = int(np.clip(pow2(largest_need), min_phases, max_phases))
        size = 2 ** int(np.floor(np.log2(size)))
        counts = np.where(resolvable, np.clip(pow2(phases), min(min_phases, size), size), 1).astype(int)
        alpha_grid = np.linspace(0, 2 * np.pi - 2 * np.pi / size, size)
        info = {"periods": int(len(period_grid)), "phases": size, "hypotheses": int(np.sum(counts)),
                "rectangle": int(len(period_grid) * size), "tolerance": float(tolerance),
                "tau_min": float(taus[0]), "tau_max": float(taus[-1]), "duration": float(duration),
                "shortest_duration": float(np.min(shortest)), "span": float(span),
                "unresolvable_below": float(period_grid[np.argmax(resolvable)]) if np.any(resolvable) else None,
                "all_unresolvable": bool(not np.any(resolvable)), "phases_needed_max": largest_need,
                "phases_capped": bool(largest_need > size), "phase_counts_range": [int(counts.min()), int(counts.max())]}
        return period_grid, alpha_grid, counts, info

    @staticmethod
    def compute_moon_ts(planet_t0, half_moon_orbit_transit_duration, half_moon_transit_duration):
        """Compute the maximum moon T0 offset (tau) for a given transit.

        Parameters
        ----------
        planet_t0 : float
            Planet transit epoch.
        half_moon_orbit_transit_duration : float
            Half the moon orbit transit duration in days.
        half_moon_transit_duration : float
            Half the moon transit duration in days.

        Returns
        -------
        float
            Maximum moon T0 tau offset in days.
        """
        # Half the orbit span is the maximum offset plus half a moon transit, see
        # compute_moon_orbit_transit_duration.
        return half_moon_orbit_transit_duration - half_moon_transit_duration

    @staticmethod
    def compute_moon_t0(planet_first_t0, planet_t0, moon_period, moon_initial_alpha, max_moon_t0_tau):
        """Compute the moon transit time and orbital phase.

        Parameters
        ----------
        planet_first_t0 : float
            First planet transit epoch.
        planet_t0 : float
            Current planet transit epoch.
        moon_period : float
            Moon orbital period in days.
        moon_initial_alpha : float
            Initial moon orbital phase in radians.
        max_moon_t0_tau : float
            Maximum moon T0 offset in days.

        Returns
        -------
        tuple
            (moon_t0, moon_phase) where moon_t0 is the transit time in days
            and moon_phase is the orbital phase in radians.
        """
        moon_phase = moon_initial_alpha + (((planet_t0 - planet_first_t0) % moon_period) / moon_period) * 2 * np.pi
        moon_tau = np.cos(moon_phase)
        moon_t0 = planet_t0 + moon_tau * max_moon_t0_tau
        return moon_t0, moon_phase

    # Root tolerance of the implicit moon offsets, in days (0.01 s).
    MOON_OFFSET_TOLERANCE = 1e-7

    @classmethod
    def solve_moon_offset(cls, phase, tau, omega, level=0.0, pick="nearest", guess=None):
        """Solve Delta - tau cos(phase + omega Delta) = level for each epoch, vectorised.

        The moon sits at x = -a_m cos(phase + omega t) from the planet on the sky (x along the
        planet motion, t from the planet mid-transit; Pandora's convention, see
        `moon_crossing_offsets`) and the planet at x = v_p t, so the moon reaches x = level v_p at
        the roots. Every root lies in [level - tau, level + tau]. With kappa = tau omega =
        v_m / v_p < 1 the left side grows monotonically and the root is unique. With kappa >= 1 the
        moon can move backwards on the sky faster than the planet moves forwards, and up to about
        2 kappa / pi + 1 roots exist: the interval is split at the turning points of the left side
        (where 1 + kappa sin(phase + omega Delta) = 0, known in closed form), every monotonic piece
        with a sign change holds one root, all are refined, and pick chooses the root, 'nearest' the
        one nearest guess (default the frozen offset level + tau cos(phase + omega level)), 'first'
        the earliest, 'last' the latest. Roots are refined by Newton steps kept inside their bracket
        (bisection when a step leaves it) to MOON_OFFSET_TOLERANCE.

        Parameters
        ----------
        phase : array_like
            Moon phase at each planet mid-transit, radians.
        tau : float
            Largest offset a_m / v_p, days.
        omega : float
            Moon angular velocity 2 pi / P, rad per day.
        level : float or array_like, optional
            Target position over v_p, days: 0 for the centre line, -/+ half the moon transit
            duration for the first and last contacts.
        pick : str or array_like of str, optional
            'nearest', 'first' or 'last', for all epochs or each.
        guess : array_like, optional
            Reference offset of 'nearest'.

        Returns
        -------
        numpy.ndarray
            Offset of each epoch in days.
        """
        phase = np.atleast_1d(np.asarray(phase, dtype=float))
        level = np.broadcast_to(np.asarray(level, dtype=float), phase.shape)
        if tau <= 0 or len(phase) == 0:
            return level.copy()
        kappa = tau * omega
        if guess is None:
            guess = level + tau * np.cos(phase + omega * level)
        guess = np.broadcast_to(np.asarray(guess, dtype=float), phase.shape)
        lo, hi = level - tau, level + tau
        if kappa < 1:
            return cls._refine_moon_offset(phase, tau, omega, kappa, level, lo, hi, guess)
        # The left side turns where its slope 1 + kappa sin(psi) is zero, psi = phase + omega Delta at
        # -asin(1 / kappa) and pi + asin(1 / kappa) (mod 2 pi): between consecutive turning points it is
        # monotonic, so those segments bracket every root exactly once.
        turns = np.array([-np.arcsin(1 / kappa), np.pi + np.arcsin(1 / kappa)])
        count = int(np.ceil(2 * kappa / (2 * np.pi))) + 1
        psi_lo = phase + omega * lo
        start = np.floor((psi_lo[:, None] - turns[None, :]) / (2 * np.pi))
        cycles = start[:, :, None] + np.arange(count + 1)[None, None, :]
        points = ((turns[None, :, None] + 2 * np.pi * cycles) - phase[:, None, None]) / omega
        points = points.reshape(len(phase), -1)
        points = np.where((points > lo[:, None]) & (points < hi[:, None]), points, hi[:, None])
        grid = np.sort(np.column_stack([lo, points, hi]), axis=1)
        values = grid - tau * np.cos(phase[:, None] + omega * grid) - level[:, None]
        # g(lo) <= 0 <= g(hi) holds exactly, but g(hi) = tau (1 - cos(psi_hi)) rounds to 0 or -1e-16 when the moon
        # turns exactly at hi; the end is then forced strictly positive so the last bracket, which holds that
        # root, is not lost (a lost root left an epoch without an offset).
        values[:, 0] = np.minimum(values[:, 0], 0.0)
        values[:, -1] = np.maximum(values[:, -1], np.finfo(float).tiny)
        # Every bracket is refined; each epoch has at least one (g(lo) <= 0 <= g(hi)).
        epochs, columns = np.nonzero((values[:, :-1] <= 0) != (values[:, 1:] <= 0))
        roots = cls._refine_moon_offset(phase[epochs], tau, omega, kappa, level[epochs], grid[epochs, columns],
                                        grid[epochs, columns + 1], guess[epochs])
        picks = np.broadcast_to(np.asarray(pick), phase.shape)[epochs]
        key = np.where(picks == "first", roots, np.where(picks == "last", -roots, np.abs(roots - guess[epochs])))
        order = np.lexsort((key, epochs))
        chosen = order[np.r_[True, epochs[order][1:] != epochs[order][:-1]]]
        return roots[chosen]

    @classmethod
    def _refine_moon_offset(cls, phase, tau, omega, kappa, level, lo, hi, guess):
        """Refine the roots of `solve_moon_offset` inside sign-change brackets [lo, hi], vectorised.

        Newton steps from the guess (clipped into the bracket), kept inside the shrinking bracket,
        with bisection when a step leaves it, to MOON_OFFSET_TOLERANCE.
        """
        def g(delta):
            return delta - tau * np.cos(phase + omega * delta) - level

        lo, hi = np.array(lo, dtype=float), np.array(hi, dtype=float)
        g_lo = g(lo)
        delta = np.clip(guess, lo, hi)
        for _ in range(200):
            value = g(delta)
            same = np.sign(value) == np.sign(g_lo)
            lo = np.where(same, delta, lo)
            g_lo = np.where(same, value, g_lo)
            hi = np.where(same, hi, delta)
            slope = 1 + kappa * np.sin(phase + omega * delta)
            with np.errstate(divide="ignore", invalid="ignore"):
                newton = delta - value / slope
            inside = np.isfinite(newton) & (newton > lo) & (newton < hi)
            new = np.where(inside, newton, 0.5 * (lo + hi))
            # Converged when the Newton step or the bracket is below the tolerance.
            done = (np.abs(value) < cls.MOON_OFFSET_TOLERANCE * np.abs(slope)) | (hi - lo < cls.MOON_OFFSET_TOLERANCE)
            delta = np.where(done, delta, new)
            if np.all(done):
                break
        return delta

    def moon_crossing_offsets(self, moon_period, moon_alpha, tau, half_moon_transit_duration, phase_epochs):
        """Return the moon centre-line crossing, window centre and duration scale of each epoch.

        The moon phase at the planet mid-transit T_e is phi_e = alpha + 2 pi ((T_e - t0) mod P) / P
        (as `compute_moon_t0`), and the moon keeps moving during the offset: relative to the
        planet it sits at x = -a_m cos(phi_e + 2 pi t / P), t from T_e, which is the sky-plane x of
        Pandora's moon to the precision of its barycentre wobble (checked in the tests). The same
        function describes both orbit senses: a retrograde Pandora moon at alpha has the sky x of a
        prograde one at alpha + pi, so the sense is not in the transit times or durations. The moon
        crosses the stellar centre line at Delta_e = tau cos(phi_e + 2 pi Delta_e / P), tau = a_m / v_p
        (`solve_moon_offset`, the root nearest the frozen offset tau cos(phi_e) when the moon is
        faster than the planet and crosses more than once), and the star limb at the first and last
        contacts Delta_1, Delta_4, the roots for x = -/+ v_p h, h half the moon transit at the planet
        speed. The window is [Delta_1, Delta_4]: its centre and its half-width over h, the factor
        by which the moon transit is longer than at the planet speed (shorter when the moon moves
        with the planet), are returned with the crossing. With moon_motion off (the frozen paper
        model) all three are tau cos(phi_e), tau cos(phi_e) and 1.

        Parameters
        ----------
        moon_period, moon_alpha : float
            Hypothesis.
        tau : float
            Largest offset a_m / v_p, days (`compute_moon_ts`).
        half_moon_transit_duration : float
            h, days.
        phase_epochs : array_like
            The times that set the moon phase of each epoch (the epochs themselves, or another
            epoch's in the scrambled nulls).

        Returns
        -------
        tuple of numpy.ndarray
            (crossing, centre, scale), offsets from the epoch in days and the duration factor.
        """
        phase_epochs = np.asarray(phase_epochs, dtype=float)
        phase = moon_alpha + (((phase_epochs - self.planet_t0) % moon_period) / moon_period) * 2 * np.pi
        frozen = np.cos(phase) * tau
        if not getattr(self, "moon_motion", False):
            return frozen, frozen, np.ones(len(frozen))
        omega = 2 * np.pi / moon_period
        n = len(phase)
        # The crossing and the two contacts in one vectorised solve; the crossing guess is the frozen offset.
        levels = np.repeat([0.0, -half_moon_transit_duration, half_moon_transit_duration], n)
        phases = np.tile(phase, 3)
        picks = np.repeat(["nearest", "first", "last"], n)
        roots = self.solve_moon_offset(phases, tau, omega, levels, picks,
                                       guess=levels + tau * np.cos(phases + omega * levels))
        crossing, first, last = roots[:n], roots[n:2 * n], roots[2 * n:]
        scale = (last - first) / (2 * half_moon_transit_duration) if half_moon_transit_duration > 0 \
            else np.ones(len(frozen))
        return crossing, 0.5 * (first + last), scale

    @staticmethod
    def impact_parameter(a_over_rstar, inc, ecc, arg_periastron):
        """Return the impact parameter at conjunction.

        Parameters
        ----------
        a_over_rstar : float
            Semimajor axis in stellar radii.
        inc : float
            Orbital inclination in degrees.
        ecc : float
            Orbital eccentricity.
        arg_periastron : float
            Argument of periastron in degrees.

        Returns
        -------
        float
            Impact parameter in stellar radii.
        """
        distance_factor = (1 - ecc ** 2) / (1 + ecc * np.sin(np.deg2rad(arg_periastron)))
        return a_over_rstar * np.cos(np.deg2rad(inc)) * distance_factor

    @staticmethod
    def min_transit_inclination(a_over_rstar, rp_over_rstar, ecc, arg_periastron):
        """Return the lowest inclination in degrees that still produces a transit.

        Parameters
        ----------
        a_over_rstar : float
            Semimajor axis in stellar radii.
        rp_over_rstar : float
            Planet radius in stellar radii.
        ecc : float
            Orbital eccentricity.
        arg_periastron : float
            Argument of periastron in degrees.

        Returns
        -------
        float
            Inclination in degrees.
        """
        distance_factor = (1 - ecc ** 2) / (1 + ecc * np.sin(np.deg2rad(arg_periastron)))
        return np.rad2deg(np.arccos(np.clip((1 + rp_over_rstar) / (a_over_rstar * distance_factor), 0, 1)))

    def max_moon_ttv(self, planet_mass=None):
        """Return the largest planet TTV, in days, that a moon in this search can cause.

        The planet orbits the planet-moon barycentre, a_m M_m / (M_p + M_m) away, so it crosses
        the star that distance divided by its orbital velocity v_p early or late. The largest
        moon mass is the largest searched radius at the largest moon density, and the widest
        orbit is the outer limit of the period grid, half the Hill period. The moon mass is the
        Chen & Kipping forecast for the largest searched radius, capped by that radius at the
        largest moon density (see `forecast_moon_mass`).

        Parameters
        ----------
        planet_mass : float, optional
            Planet mass in Earth masses. Defaults to the largest of the planet mass grid.

        Returns
        -------
        float
            TTV amplitude in days.
        """
        planet_mass = np.max(self.planet_mass_grid) if planet_mass is None else planet_mass
        mass = planet_mass * M_earth_to_M_sun
        moon_mass = forecast_moon_mass(self.max_radius, self.max_moon_density)  # Earth masses
        widest_period = self.max_moon_period(planet_mass)
        moon_a = self.compute_semimajor_axis(mass, widest_period)
        offset = self.compute_max_moon_offset(moon_a, self.planet_semimajor_axis, self.planet_period)
        return float(offset * moon_mass / (planet_mass + moon_mass))

    def transit_semimajor_axis(self):
        """Return the planet semi-major axis in solar radii that sets transit durations and shapes.

        After the fold fit this is the fitted a/R* times the stellar radius (audit item B4);
        before it, or without it, the semi-major axis from the inputs.
        """
        if self.planet_a_over_rstar is not None:
            return self.planet_a_over_rstar * self.star_radius
        return self.planet_semimajor_axis * AU_TO_RSUN

    def moon_template_params(self):
        """Return the batman parameters that define the moon transit templates.

        Returns
        -------
        batman.TransitParams
            Planet geometry with no radius set.
        """
        params = batman.TransitParams()
        params.t0 = 10  # time of inferior conjunction
        params.per = self.planet_period
        params.a = self.transit_semimajor_axis() / self.star_radius  # in stellar radii
        params.inc = self.planet_inc
        params.ecc = self.planet_ecc
        params.w = self.planet_arg_periastron
        params.u = self.ab
        params.limb_dark = "quadratic"
        return params

    def search_input(self, moon_period, moon_alpha, planet_mass, max_moon_period, impact_param):
        """Build the search hypothesis for one moon period and initial phase.

        See `search_inputs` for the parameters.
        """
        return self.search_inputs(moon_period, [moon_alpha], planet_mass, max_moon_period, impact_param)[0]

    def search_inputs(self, moon_period, moon_alphas, planet_mass, max_moon_period, impact_param):
        """Build the search hypotheses for one moon period and several initial phases.

        The durations do not depend on the phase, so they are computed once.

        Parameters
        ----------
        moon_period : float
            Moon period in days.
        moon_alphas : iterable of float
            Initial moon phases in radians.
        planet_mass : float
            Planet mass in Earth masses.
        max_moon_period : float
            Largest moon period searched, which sets the data window.
        impact_param : float
            Planet impact parameter.

        Returns
        -------
        list of SearchInput
            One hypothesis per phase, with the moon offset limited to a_m / v_p.
        """
        transit_a = self.transit_semimajor_axis()
        moon_radius = self.max_radius * R_earth_to_R_sun
        mass = planet_mass * M_earth_to_M_sun
        # G11: the moon transit duration follows the transit geometry (the fitted one after the fold
        # fit). The offsets a_m / v_p use the planet speed measured by the input transit duration.
        moon_transit_duration = self.conjunction_time_factor() * self.compute_transit_duration(
            self.star_radius, transit_a, self.planet_period, moon_radius, impact_param)
        self.log_planet_speed()
        orbit_duration = moon_transit_duration + 2 * self.moon_offset(self.compute_semimajor_axis(mass, moon_period))
        max_orbit_duration = moon_transit_duration + 2 * self.moon_offset(
            self.compute_semimajor_axis(mass, max_moon_period))
        return [SearchInput(moon_period, moon_alpha, self.min_radius,
                            impact_param, max_orbit_duration, moon_transit_duration, orbit_duration,
                            moon_transit_duration / 2, orbit_duration / 2, max_orbit_duration / 2)
                for moon_alpha in moon_alphas]

    def moon_window_half_width(self):
        """Return the half-width in days of the widest searched moon window around each epoch."""
        mass = np.max(self.planet_mass_grid) * M_earth_to_M_sun
        max_period = self.max_moon_period(np.max(self.planet_mass_grid))
        return self.search_input(max_period, 0.0, self.planet_mass, max_period,
                                 self.planet_impact_param).half_moon_max_orbit_transit_duration

    def epoch_distance(self, time):
        """Return the distance in days from each time to the nearest planet epoch: the linear ephemeris
        plus the epoch's offset when the timing pre-pass measured one (`epoch_offset`)."""
        time = np.asarray(time, dtype=float)
        if len(time) == 0:
            return time
        phase = (time - self.planet_t0) / self.planet_period
        numbers = np.round(phase)
        offsets = np.array([self.epoch_offset(n) for n in numbers]) if getattr(self, "epoch_offsets", None) else 0.0
        return np.abs(time - self.planet_t0 - numbers * self.planet_period - offsets)

    def epoch_offset(self, number_or_t0, is_time=False):
        """Return the measured offset in days of the barycentre transit of an epoch (by epoch number, or by
        its linear-ephemeris time with is_time), 0 when none was measured (see `measure_epoch_offsets`)."""
        offsets = getattr(self, "epoch_offsets", None)
        if not offsets:
            return 0.0
        number = round((number_or_t0 - self.planet_t0) / self.planet_period) if is_time else int(number_or_t0)
        return offsets.get(number, 0.0)
