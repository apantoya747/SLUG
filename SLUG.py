import ast
import csv
import math
import time
from pathlib import Path
import matplotlib.pyplot as plt

# written by Aidan Pantoya
# ME 697 - hydrocode project
# SLUG - Shock-Loading Under General conditions
# THis project details a one dimensional lagrangian hydrovode with artificial viscosity
# It is controlled via a input file, detailed further below.
# The matplotlib is the only necessary download ('pip install matplotlib')
# This script and the input deck are the only things  needed to run the code
#  outputs save figures within the /outputs directory
# You do not need to change any filepaths - run directly from this script (cd into the SLUG directory) 

# Line 652 is where you put the name of you input deck file

# The initial input deck is configured to run through all the scenarios asked for in the class project document (nonreactive & HVRB; FLyer 1 to 2 km/s)
# this takes ~ 7 to 10 seconds per simulation with the 35 zone per mm mesh - on a single Macbook M5 CPU core

# SOURCES:
# all equations are cited to an equation sheet from class or an outside source:
	# HC: Hydrocode_Eqns
	# CP: ME697_Class_Project
	# HV: = HVRB_Eqns

# AI useage statement. Plotting functions were written with assistance from GitHUB Copliot. There are aditional sections assisted with AI and are noted at the function headers. VS code autocomplete recommendations were occasionally accepted when code was good.
# Numerical methods, equation implementation, and verifications were written by Aidan Pantoya.

def shock_speed(compression, mat):# Mie-Gruneisen EOS
	# CP: Eq. 7; and HC: Compression.
	c0 = mat["c0"]
	s1=mat["s1"]
	s2=mat["s2"]
	a = 1.0 - s1 * compression
	sluggin=2.0 * c0 / (a+math.sqrt(a*a - 4.0* s2 *compression * compression)) 
	return sluggin

def hugoniot_pressure(compression, mat):
	# from CP: equation 3.  PH = up^2 / (V0 - V)
			# CP equ 5: up = compression*Us
	# CP eq5: since V0 - V = V0*compression = compression/rho0, PH=rho0*compression* Us^2
	u_s=shock_speed(compression, mat)
	return mat["rho0"]*compression*u_s*u_s

def eos_pressure(rho, e, mat):
	# CP eq2 & 3 & 4.
	#  P = rho0*Gamma0*e + (1/(V0 - V) - rho0*Gamma0/2) * (compression*Us)^2
			# written as P = PH + rho0*Gamma0*(e - (up^2 / 2))
	compression=1.0 - mat["rho0"] / rho
	us=shock_speed(compression, mat)
	up=compression*us
	e_hugoniot=0.5*up* up
	return hugoniot_pressure(compression, mat) + mat["rho0"]*mat["gamma0"]*(e - e_hugoniot)

def eos_sound_speed(rho, p, mat):
	# HC Sounds speed: c = (1/rho) * sqrt( rho0*Gamma0 * (P + deH/dV) - dPH/dV ), deH/dV = 0.5 * ((V0 - V) dPH/dV - PH)
	rho0=mat["rho0"]
	compression=1.0-rho0 / rho
	v0_minus_v=compression / rho0
	ph=hugoniot_pressure(compression, mat)
 
	# CP eq 3: PH = rho0 * compression * Us^2 and compression = 1 - V/V0. So d(compression)/dV =-rho0, and dPH/dV = -rho0 * (Us^2 + 2 compression Us dUs/d(compression))
	u_s=shock_speed(compression, mat)
 
	# dtUs/d(compression) found from CP equation 7: Us = 2 c0 / D with D = a + R 
											# a = 1 - s1 compression
												#  R = sqrt(a^2 - 4 s2 compression^2).
													# dUs/d(compression) = -Us * (dD/d(comprssion)) / D 
														# dD/d(compression) = -s1 +(-s1 a - 4 s2 compression) / R
	s1=mat["s1"]
	s2=mat['s2']
	a=1.0-s1*compression
	r=math.sqrt(a*a-4.0*s2*compression*compression)
	d=a+r
	dd_dcompression= -s1 + (-s1*a - 4.0 * s2 * compression) / r
	dus =  -shock_speed(compression, mat)*dd_dcompression/ d
	dph_dv= -mat["rho0"] ** 2 * (u_s*u_s + 2.0*compression*u_s*dus)
 
	deh_dv=0.5*(v0_minus_v*dph_dv-ph)
	inside=rho0*mat["gamma0"]*(p + deh_dv)-dph_dv
	if inside <= 0.0: #safeguard
		return None
	return math.sqrt(inside) / rho

def build_hvrb(deck, mat):

	# HV:
		# deS/dV = -Psolid(V, eS), eS(V0) = 0
			# compression = 1 - V/V0, so dV = -V0 d(compression) = -d(compression)/rho0
				# deS/d(compression) = Psolid(compression, eS) / rho0 
					# runge-kutta 4th order finite difference integration
	rho0 = mat["rho0"]	
	isencompressionmin = -1.0
	isencompressionmax= 0.8
	isencompressionstep = 0.001 
	steps_up =round(isencompressionmax/isencompressionstep)
	steps_down = round(-isencompressionmin/isencompressionstep)
	table=[0.0] * (steps_down+steps_up+1)
	e=0.0

	def rk4(compression, e, h): # I consulted Google AI overview for possible ways to integrate this. RK4 (Runge-Kutta fourth order) seeming fitting: https://en.wikipedia.org/wiki/Runge%E2%80%93Kutta_methods
		k1 =eos_pressure(rho0/(1.0 - compression), e, mat) / rho0
		k2=eos_pressure(rho0/(1.0 - (compression+0.5 *h)), e +0.5*h*k1,mat) / rho0
		k3= eos_pressure(rho0/(1.0 - (compression+0.5 *h)), e +0.5*h*k2, mat) / rho0
		k4= eos_pressure(rho0/ (1.0 - (compression+ h)), e +h *k3, mat)/rho0
		return e+h/6.0 * (k1+2.0 * k2+2.0 *k3 + k4)
	
	for i in range(1, steps_up + 1):
		e = rk4((i-1) * isencompressionstep, e, isencompressionstep)
		table[steps_down+ i] = e
	e = 0.0
	for i in range(1, steps_down + 1):
		e = rk4(-(i - 1)*isencompressionstep, e, -isencompressionstep)
		table[steps_down - i] = e
	isentable = table
		
    
	# HVRD parameters
	return {
		"PR":deck["hvrb_PR_GPa"],
		"ZR": deck["hvrb_ZR"],"MR": deck["hvrb_MR"],"XR":deck["hvrb_XR"],
		"PI": deck["hvrb_PI_GPa"],"tau0": deck["hvrb_tau0_us"],
		"cv":  deck["hvrb_CV_J_g_K"]* 1.0e-3, # 1 J/g = 1e-3 MJ/kg, so C_V [J/(g K)] --> [MJ/(kg K)]. make sure to convert, caused a bug where things ran very slow. this should be the only velue that has to be converted
		"T0": deck["hvrb_T0_K"],
		"gamma": 2.0* mat["s1"]-1.0,  # CP eq 8 & HV: Detonation Products
		"Q": deck[mat["name"] + "_products_Q_MJ_kg"],
		"phi_end": deck["hvrb_XR"]**(1.0 / deck["hvrb_MR"]),  # HV: HVRB Topology
		"isentrope":isentable, # decided to calculate a lookup table for the isentrope using RK4 integration instead of recalculating each cycle
	}

def build_mesh(deck, flyer_speed, burn_on): # mesh and initial state follows HC
	x =[0.0]
	cell_material = [None]
	mass = [0.0]
	cell_velocity=[0.0]
	reg_cell=[-1]
	regions=zip(deck["region_materials"], deck["region_thicknesses_mm"], deck["region_moves_with_flyer"])
	
	for reg_num, (name, thic, moves) in enumerate(regions):
		mat = {"name": name,"rho0": deck[name + "_rho0_g_cm3"],"c0": deck[name + "_c0_km_s"],"s1": deck[name + "_s1"],"s2": deck[name + "_s2"],"gamma0": deck[name + "_gamma0"]}
		
		if burn_on and name in deck["hvrb_materials"]:
			mat["hvrb"] = build_hvrb(deck, mat)
		zones = round(thic*deck["zones_per_mm"])
		dx=thic/zones
		for _ in range(zones):
			x.append(x[-1] + dx)
			cell_material.append(mat)
			mass.append(mat["rho0"] * dx)  # HC: Mk = rho0 * (x_{k+1/2} - x_{k-1/2})
			cell_velocity.append(flyer_speed if moves else 0.0)
			reg_cell.append(reg_num)

	# HC- void on boundaries
	cell_material.append(None)
	mass.append(0.0)
	cell_velocity.append(0.0)
	reg_cell.append(-1)

	kmax=len(x) - 1
	rho = [0.0]*(kmax + 2)
	c = [0.0]*(kmax + 2)
	for k in range(1, kmax + 1):
		rho[k]=cell_material[k]["rho0"]  # HC: rho= rho0, e =P =q= 0,c =c0
		c[k]=cell_material[k]["c0"]

	# HC: fac velo = mom-wghted velo of two cells sharing it
	u = []
	for j in range(kmax + 1):
		u.append((mass[j]*cell_velocity[j] + mass[j + 1]*cell_velocity[j + 1])/(mass[j] + mass[j + 1]))

	return {
		"kmax": kmax,
		"x": x,
		"u": u,
		"mass": mass,
		"cell_material": cell_material,
		"region_of_cell": reg_cell,
		"rho": rho,
		"e": [0.0] * (kmax + 2),
		"P": [0.0] * (kmax + 2),
		"q": [0.0] * (kmax + 2),
		"c": c,
		"phi": [0.0] * (kmax + 2),  # HV: HVRB history variable
		"lam": [0.0] * (kmax + 2),  # HV: HVDB progress variable
		
		"peak_P": [0.0] * (kmax + 2),
		"rho_at_peak_P": [0.0] * (kmax + 2), # density paired with peak_P, so we can get the (rho, P) state the cell peaked at
		"arrival_time": [None] * (kmax + 2),
		"compression_range": {},
	}

def total_energy(state): # energy per unit area is sum of M_k * (e_k + 0.5*ubar_k^2). you would think should always be conserved but it depends on how mr developer is feeling
	u, mass, e = state["u"], state["mass"], state["e"]
	total = 0.0
	for k in range(1, state["kmax"] + 1):
		ubar = 0.5 * (u[k - 1] + u[k])
		total += mass[k] * (e[k] + 0.5 * ubar * ubar)
	return total

def compute_time_step(state, cfl_safety_factor): # HC: Courant Friedrick Lewy condition (CFL)
	x, u, c = state["x"], state["u"], state["c"]
	smolboi = None
	for k in range(1, state["kmax"] + 1):
		dx = x[k] - x[k - 1]
		speed=abs(0.5 * (u[k - 1] + u[k])) + c[k]
		dt_cell=dx / speed
		if smolboi is None or dt_cell< smolboi:
			smolboi=dt_cell
	return cfl_safety_factor*smolboi

def advnc_cycl(state, dt, dt_previous, deck, time_new, tens_rec):
	# HC: advance one cycle from n to n+1. u goes from n-1/2 to n+1/2
	# dt = dt^n, dt_previous = dt^(n-1)
	# tensile is recorded if/when a cell becomes tensile first
	kmax=state["kmax"]
	x,u,mass=state["x"], state["u"], state["mass"]
	rho,e,P,q,c=state["rho"], state["e"], state["P"], state["q"], state["c"]
	cell_material=state["cell_material"]

	u_old=u[:]  # u at n - 1/2
	rho_old=rho[:]  # rho at n

	# HC: dt uses tim-centred 0.5*(dt^(n-1) + dt^n)
	dt_velocity = 0.5 * (dt_previous + dt)
	for j in range(0, kmax + 1):
		node_mas = 0.5*(mass[j] + mass[j + 1])
		force = (P[j] - P[j + 1]) + (q[j] - q[j + 1])
		u[j] = u_old[j] + dt_velocity*force/node_mas

	# HC: positions and densities from Cell Kinematics and Cell Density
	for j in range(0, kmax + 1):
		x[j]=x[j]+ u[j]*dt
	for k in range(1, kmax + 1):
		rho[k]=mass[k]/(x[k]-x[k-1])

	# HC: from Total Energy
	for k in range(1, kmax + 1):
		# face stress on left (k-1/2) and rigt (k+1/2) - mass-wgted P, avged q
		stress_lef=(mass[k]*P[k -1] + mass[k-1] * P[k]) / (mass[k] + mass[k - 1]) +0.5 * (q[k]+q[k-1])
		stress_rit=(mass[k + 1] *P[k]+mass[k] * P[k +1])/ (mass[k] + mass[k + 1]) + 0.5 * (q[k] + q[k+1])
		wrk=dt / mass[k] * (stress_lef * u[k - 1] - stress_rit * u[k])
		kin_old= 0.5 * (u_old[k]+u_old[k - 1])  # cell-mean velocity at n - 1/2
		kin_new=0.5 * (u[k]+u[k - 1])
		# HC: (1/8)[(u+u)^2 - (u+u)^2] is 0.5*ubar_old^2 - 0.5*ubar_new^2
		kin_change= 0.5*kin_old**2 - 0.5 * kin_new**2
		e[k]=e[k]+wrk+kin_change

	# HV: adding burn after energy for reactive cells: Phi^n from P^n, then phi^(n+1) = min(phi^n + Phi^n * dt^n, phi_end), then lambda^(n+1) = F^-1(phi^(n+1))
	phi, lam= state["phi"], state["lam"]
	for k in range(1, kmax + 1):
		hv=cell_material[k].get("hvrb")
		if hv is not None:
				
			hvrbreactpot = (1.0/hv["tau0"]) * (max(P[k]-hv["PI"], 0.0)/hv["PR"])**hv["ZR"] # HV: Phi(P) = (1/tau0) * (max(P - PI, 0) / PR)^ZR
			phi[k] = min(phi[k]+ hvrbreactpot*dt, hv["phi_end"])
			
			if phi[k]>=hv["phi_end"]: # HV: HVRB Topology. extent of reaction lanbda = F^-1(phi). lamda = 1 - (1 - phi^MR / XR)^XR for phi <= phi_end, then lambda = 1 for phi > phi_end
				lam[k] = 1.0
			else:
				lam[k] = 1.0-(1.0-phi[k]**hv["MR"] / hv["XR"])** hv["XR"]

	# HC: Pressure & sound sped
	#    HV: reactive cells use mixture closure and mixture sound speed
	pushin_P = state["peak_P"]
	arriv_tim = state["arrival_time"]
	compression_range = state["compression_range"]
	rho_pushin_P = state["rho_at_peak_P"]
	for k in range(1, kmax+1):
		mat = cell_material[k]
		p_before=P[k]  # P^n, to intrpolate shok arival time
		reactive="hvrb" in mat
		if reactive:
			# HV:
				# theta = C_V*T
					# P_solid(V, e_s) - rho0*Gamma0*CV*TS(V)
						# TS = T0*exp(Gamma0*compresion)
							# ec(V) = eS(V) - CV*TS(V)
								# theta = e - (1 - lamda)*ec + lambda*Q
									# P = (1 - lambda)*(Pc+rho0*Gama0*theta)+lambda*(gamma - 1)*rho*theta
			hv=mat["hvrb"]
			rho0 = mat["rho0"]
			compresion = 1.0 - rho0 / rho[k]
   
			# linear interpolation
			table  = hv["isentrope"]
			isencompressionmin = -1.0
			isencompressionstep =0.001 
			pos=(compresion-isencompressionmin) / isencompressionstep
			if pos <= 0.0:
				e_s=table[0]
			elif pos >= len(table)-1:
				e_s = table[-1]
			else:
				i=int(pos)
				fraction= pos-i
				e_s=table[i]+fraction*(table[i+1]-table[i])
   
			cv_t_s = hv["cv"] * hv["T0"]*math.exp(mat["gamma0"]*compresion)
			e_col = e_s -cv_t_s
			p_col = eos_pressure(rho[k], e_s, mat) - rho0*mat["gamma0"]*cv_t_s
			theta= e[k]-(1.0-lam[k]) *e_col + lam[k] * hv["Q"]
			P[k] = (1.0-lam[k])*(p_col + rho0 * mat["gamma0"]*theta) + lam[k]*(hv["gamma"]-1.0)*rho[k] * theta

		else:
			P[k]=eos_pressure(rho[k], e[k], mat)
		if P[k] < 0.0:
			# get first tensile cell given tolerance
			if tens_rec["cell"] is None and P[k] < -deck["tensile_tolerance_GPa"]:
				tens_rec["cell"]=k
				tens_rec["time_us"]= time_new
				tens_rec["x_mm"]=0.5*(x[k - 1]+ x[k])
				tens_rec["pressure_GPa"]=P[k]
			P[k] =0.0
   
		if reactive:
			# HV: c^2 = (1 - lambda) c_solid^2 + labda c_gas^2
			# pressure = Pc +rho0*Gamma0*theta
			# c_gas^2 = gamma*(gamma - 1)*theta.
			hv=mat["hvrb"]
			gs_c_squared = max(hv["gamma"]*(hv["gamma"]-1.0) * theta, 0.0)
			if lam[k]>= 1.0:
				c[k]= math.sqrt(gs_c_squared)
			sol_pressure=p_col+mat["rho0"]* mat["gamma0"]*theta
			sol_pressure=max(sol_pressure, 0.0) # P >= 0 floor
			sol_c = eos_sound_speed(rho[k], sol_pressure, mat)
			if sol_c is None:
				c[k] =None
			else:
				c[k] =math.sqrt((1.0-lam[k]) * sol_c**2 +lam[k]*gs_c_squared)
		else:
			c[k] =eos_sound_speed(rho[k], P[k], mat)
   
		if c[k] is None:
			# Hugoniot may turn over and leead to c^2 < 0 when cell is at P = 0, so use c0
			c[k]=mat["c0"]
			tens_rec["sound_speed_fallbacks"] += 1

		if P[k] > pushin_P[k]:
			pushin_P[k] = P[k]
			rho_pushin_P[k] = rho[k]
		if arriv_tim[k] is None and P[k] > deck["shock_arrival_pressure_GPa"]:
			frac = (deck["shock_arrival_pressure_GPa"]-p_before) / (P[k] - p_before)
			arriv_tim[k] = time_new - dt*(1.0-frac)
		compression = 1.0-mat["rho0"] / rho[k]
		lims = compression_range.setdefault(mat["name"], [compression, compression])
		lims[0]=min(lims[0],compression)
		lims[1]=max(lims[1],compression)

	# HC: artificial viscocity
	bl = deck["artificial_viscosity_linear"]
	bq = deck["artificial_viscosity_quadratic"]
	for k in range(1, kmax + 1):
		velo_jum = u[k - 1] - u[k]  # positive in compression
		if velo_jum > 0.0 and rho[k] - rho_old[k] > 0.0:
			q[k] = bl * rho[k] * c[k] * velo_jum + bq * rho[k] * velo_jum ** 2
		else:
			q[k] = 0.0
	return compute_time_step(state, deck["cfl_safety_factor"])

def snap(state, time):
	kmax = state["kmax"]
	x = state["x"]
	return {
		"time_us": time, "x_face": x[:], "u": state["u"][:],
		"x_cell": [0.5*(x[k - 1] + x[k]) for k in range(1, kmax + 1)],
		"rho":state["rho"][1:kmax + 1],
		"P":state["P"][1:kmax + 1],
		"e":state["e"][1:kmax + 1],
		"q":state["q"][1:kmax + 1],
		"c":state["c"][1:kmax + 1],
		"lam":state["lam"][1:kmax + 1],
		"region": state["region_of_cell"][1:kmax + 1],
	}


def run_it_up(deck, flyer_speed, burn_on): # runs a single shock with nonreactive or hvrb model. outputs tracers, some snapshots, t-x diagram sampling, and verficication info
	start_your_engines = time.time()
	state = build_mesh(deck, flyer_speed, burn_on)
	kmax = state["kmax"]
	x_initial = state["x"][:]

	tracers = []
	for name, x0 in zip(deck["tracer_names"], deck["tracer_x0_mm"]):
			
		nerf = 0
		for j in range(len(x_initial)):
			if abs(x_initial[j] - x0) < abs(x_initial[nerf] - x0):
				nerf = j
  
		nerc = 1
		nerc_d = None
		for k in range(1, len(x_initial)):
			distance = abs(0.5 * (x_initial[k - 1] + x_initial[k]) - x0)
			if nerc_d is None or distance < nerc_d - 1e-12:
				nerc = k
				nerc_d = distance
  
		tracers.append({
			"name": name,
			"x0": x0,
			"face": nerf, "cell": nerc,
			"rows": [],
		})

	snapshots=[]
	next_snapshot=0
	tXD={"t":[],"x_face":[], "P":[]}
	tens_rec={"cell": None, "time_us": None, "x_mm": None, "pressure_GPa": None, "sound_speed_fallbacks": 0}

	en_init=total_energy(state)
	energy_drift_before_tensile=0.0# largest |E/E0 - 1| until first tensile cell
	energy_drift_all=0.0 # largest |E/E0 - 1| over run

	t = 0.0
	cycle = 0
	dt = compute_time_step(state, deck["cfl_safety_factor"])
	dt_prev = dt

	while t < deck["termination_time_us"]:
		t_new = t + dt
		dt_nex=  advnc_cycl(state, dt, dt_prev, deck, t_new, tens_rec)
		t_velocity=t +0.5*dt
		t = t_new
		cycle += 1

		drift = abs(total_energy(state)/en_init - 1.0)
		energy_drift_all = max(energy_drift_all, drift)
		if tens_rec["cell"] is None:
			energy_drift_before_tensile = max(energy_drift_before_tensile, drift)

		if cycle % deck["tracer_every_n_cycles"] == 0:
			for tracer in tracers:
				k = tracer["cell"]
				j = tracer["face"]
				tracer["rows"].append([
					t, t_velocity, state["x"][j], state["u"][j],
					state["rho"][k], state["P"][k], state["e"][k], state["q"][k], state["lam"][k],
				])

		if cycle % deck["txd_every_n_cycles"] == 0:
			tXD["t"].append(t)
			tXD["x_face"].append(state["x"][:])
			tXD["P"].append(state["P"][1:kmax + 1])

		while next_snapshot < len(deck["snapshot_times_us"]) and t >= deck["snapshot_times_us"][next_snapshot]:
			snapshots.append(snap(state, t))
			next_snapshot += 1

		dt_prev = dt
		dt = dt_nex

	total_real_time=time.time()-start_your_engines
	
	# VERIFICATION CALCULATIONSS FOR SECTION 6: !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
 
	print(f"\n\nFlyer {flyer_speed:.2f} km/s: {kmax} cells, {cycle} cycles, t = {t:.3f} us, execution time = {total_real_time:.1f} s")

	if tens_rec["cell"] is not None:
		print(f".      tensile cell: k = {tens_rec['cell']} (x = {tens_rec['x_mm']:.3f} mm) at t = {tens_rec['time_us']:.4f} us. P before floor = {tens_rec['pressure_GPa']:.4f} GPa")
	
	if tens_rec["sound_speed_fallbacks"] > 0:
		print(f".      cs back to c0 in {tens_rec['sound_speed_fallbacks']} cellupdates; energy drift: {energy_drift_before_tensile:.2e} before first tensile cell; {energy_drift_all:.2e} through run")
	
 
	mincom = min(lim[0] for lim in state['compression_range'].values())
	maxcom = max(lim[1] for lim in state['compression_range'].values())
	
	print(f"*.      compression range: min = {mincom:.4f}; max = {maxcom:.4f}")
 
  
	# plugging e = e_H back ino eos_pressure to reproduce P_H
	plug = eos_pressure(state['rho'][1], 0.5*(1.0-state['cell_material'][1]['rho0']/state['rho'][1])**2 * shock_speed(1.0-state['cell_material'][1]['rho0']/state['rho'][1], state['cell_material'][1])**2, state['cell_material'][1])
	plug2 = hugoniot_pressure(1.0-state['cell_material'][1]['rho0']/state['rho'][1], state['cell_material'][1])
	print(f"*.      EOS check: P(e=e_H) = {plug:.6f} GPa vs P_H = {plug2:.6f} GPa")

	# does Al reshock land near Al principal Hugoniot. compare peak P against P_H at the compresion it peaked at
 
	k_reshock = 1
	k_reshockd = None
	for k in range(1, len(x_initial)):
		disance = abs(0.5 * (x_initial[k - 1] + x_initial[k]) - 5)
		if k_reshockd is None or disance < k_reshockd - 1e-12:
			k_reshock = k
			k_reshockd = disance
    
	mat_reshock = state["cell_material"][k_reshock]
	compression_reshock = 1.0 - mat_reshock["rho0"] / state["rho_at_peak_P"][k_reshock]
	print(f"*.      second shock vs. principal Hugoniot ({mat_reshock['name']} cell at x=5mm): P_peak = {state['peak_P'][k_reshock]:.4f} GPa vs P_H = {hugoniot_pressure(compression_reshock, mat_reshock):.4f} GPa")

	# VERIFICATION CALCULATIONS FOR SECTION 6: ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
 
	return {
		"flyer_speed": flyer_speed,
		"burn_on": burn_on,
		"zones_per_mm": deck["zones_per_mm"],
		"cells": kmax, "cycles": cycle,
		"real_seconds": total_real_time,
		"tracers": tracers,"snapshots": snapshots,"txd": tXD,
		"tensile": tens_rec,
		"energy_drift_before_tensile": energy_drift_before_tensile,
		"energy_drift_all": energy_drift_all,
		"x0_cell": [0.5 * (x_initial[k - 1] + x_initial[k]) for k in range(1, kmax + 1)],
		"region_of_cell": state["region_of_cell"][1:kmax + 1],
		"peak_P": state["peak_P"][1:kmax + 1],
		"arrival_time": state["arrival_time"][1:kmax + 1],
		"compression_range": state["compression_range"],
		"lam_final": state["lam"][1:kmax + 1],
	}







# Plots and results writing heavily aided by GitHUB copilot ------------------------------------------------------
def write_results(result, output_dir):
	"""Write tracer histories (high rate) and full-field snapshots (low rate) as CSV files."""
	tag = f"{result['flyer_speed']:.2f}kms"
	tracer_header = ["t_us", "t_velocity_us", "x_mm", "u_km_s", "rho_g_cm3", "P_GPa", "e_MJ_kg", "q_GPa", "lambda"]
	for tracer in result["tracers"]:
		with open(output_dir / f"tracer_{tracer['name']}_{tag}.csv", "w", newline="", encoding="utf-8") as f:
			writer = csv.writer(f)
			writer.writerow(tracer_header)
			writer.writerows(tracer["rows"])

	for snap in result["snapshots"]:
		stamp = f"{snap['time_us']:.3f}us"
		with open(output_dir / f"snapshot_cells_{tag}_{stamp}.csv", "w", newline="", encoding="utf-8") as f:
			writer = csv.writer(f)
			writer.writerow(["x_mm", "rho_g_cm3", "P_GPa", "e_MJ_kg", "q_GPa", "c_km_s", "lambda", "region"])
			for i in range(len(snap["x_cell"])):
				writer.writerow([snap["x_cell"][i], snap["rho"][i], snap["P"][i], snap["e"][i],
					snap["q"][i], snap["c"][i], snap["lam"][i], snap["region"][i]])
		with open(output_dir / f"snapshot_faces_{tag}_{stamp}.csv", "w", newline="", encoding="utf-8") as f:
			writer = csv.writer(f)
			writer.writerow(["x_mm", "u_km_s"])
			for i in range(len(snap["x_face"])):
				writer.writerow([snap["x_face"][i], snap["u"][i]])

def plot_pdv(results, deck, output_dir):
	"""Velocity of PDV tracer vs time, one curve per flyer speed, with first tensile time marked."""
	fig, axis = plt.subplots(figsize=(8, 5))
	for result in results:
		for tracer in result["tracers"]:
			if tracer["name"] != deck["pdv_tracer_name"]:
				continue
			times = [row[0] for row in tracer["rows"]]
			speeds = [row[3] for row in tracer["rows"]]
			line, = axis.plot(times, speeds, label=f"{result['flyer_speed']:.2f} km/s flyer")
			if result["tensile"]["cell"] is not None:
				axis.axvline(result["tensile"]["time_us"], color=line.get_color(), linestyle=":")
	axis.set_xlabel("time [us]")
	axis.set_ylabel("interface velocity [km/s]")
	axis.set_title(f"SLUG ({model_label(results[0]['burn_on'])}): " + deck["pdv_tracer_name"] + " velocity (dotted line = first tensile cell)")
	axis.legend()
	axis.grid(True)
	fig.savefig(output_dir / "pdv_traces.png", dpi=150)
	plt.close(fig)

def plot_detonation_characteristics(results, deck, output_dir): 
	"""Local shock-front speed vs. run distance into Material X for each flyer speed, against D_CJ."""
	reactive_results = [r for r in results if r["burn_on"]]
	if not reactive_results:
		return
	he_name = deck["hvrb_materials"][0]
	he_index = deck["region_materials"].index(he_name)
	he_entrance_x = sum(deck["region_thicknesses_mm"][:he_index])
	gamma = 2.0 * deck[he_name + "_s1"] - 1.0
	Q = deck[he_name + "_products_Q_MJ_kg"]
	D_CJ = math.sqrt(2.0 * (gamma ** 2 - 1.0) * Q)

	fig, axis = plt.subplots(figsize=(8, 5))
	summary = []
	for result in reactive_results:
		arrival_time, x0_cell, region_of_cell = result["arrival_time"], result["x0_cell"], result["region_of_cell"]
		he_cells = sorted((i for i, region in enumerate(region_of_cell) if deck["region_materials"][region] == he_name),
			key=lambda i: x0_cell[i])
		stride = max(1, len(he_cells) // 15)
		run_positions, speeds, run_distance = [], [], None
		for i in range(0, len(he_cells) - stride, stride):
			i1, i2 = he_cells[i], he_cells[i + stride]
			t1, t2 = arrival_time[i1], arrival_time[i2]
			if t1 is None or t2 is None or t2 <= t1:
				continue
			x1, x2 = x0_cell[i1], x0_cell[i2]
			speed = (x2 - x1) / (t2 - t1)
			run_positions.append(x1 - he_entrance_x)
			speeds.append(speed)
			if speed >= D_CJ and run_distance is None:
				run_distance = x1 - he_entrance_x
		label = f"{result['flyer_speed']:.2f} km/s"
		label += f" (detonates, run = {run_distance:.2f} mm)" if run_distance is not None else " (no detonation)"
		axis.plot(run_positions, speeds, marker="o", markersize=3, label=label)
		summary.append((result["flyer_speed"], run_distance))

	axis.axhline(D_CJ, color="black", linestyle="--", label=f"D_CJ = {D_CJ:.2f} km/s")
	axis.set_xlabel(f"run distance into {he_name} [mm]")
	axis.set_ylabel("local shock-front speed [km/s]")
	axis.set_title(f"SLUG: detonation characteristics (shock speed vs. run distance into {he_name})")
	axis.legend(fontsize=8)
	axis.grid(True)
	fig.savefig(output_dir / "detonation_characteristics.png", dpi=150)
	plt.close(fig)

def plot_snapshots(result, output_dir):
	"""Pressure and velocity profiles at each snapshot time for one flyer speed."""
	fig, (axis_p, axis_u) = plt.subplots(2, 1, figsize=(9, 8), sharex=True)
	for snap in result["snapshots"]:
		label = f"{snap['time_us']:.2f} us"
		axis_p.plot(snap["x_cell"], snap["P"], label=label)
		axis_u.plot(snap["x_face"], snap["u"], label=label)
	axis_p.set_ylabel("pressure [GPa]")
	axis_u.set_ylabel("velocity [km/s]")
	axis_u.set_xlabel("x [mm]")
	axis_p.set_title(f"SLUG ({model_label(result['burn_on'])}): snapshots, {result['flyer_speed']:.2f} km/s flyer")
	axis_p.legend(ncol=3, fontsize=8)
	axis_p.grid(True)
	axis_u.grid(True)
	fig.savefig(output_dir / f"snapshots_{result['flyer_speed']:.2f}kms.png", dpi=150)
	plt.close(fig)

def model_label(burn_on):
	return "HVRB" if burn_on else "nonreactive"

def plot_txd(result, output_dir):
	"""t-x diagram with a pressure heat map.. The mesh is Lagrangian, so every cell is drawn where it
	actually is; x is horizontal and t vertical."""
	txd = result["txd"]
	times = txd["t"]
	x_corners = txd["x_face"]
	t_corners = [[t] * len(x_corners[0]) for t in times]
	fig, axis = plt.subplots(figsize=(9, 7))
	mesh = axis.pcolormesh(x_corners, t_corners, txd["P"][:-1], cmap="inferno", shading="flat")
	fig.colorbar(mesh, ax=axis, label="pressure [GPa]")
	axis.set_xlabel("x [mm]")
	axis.set_ylabel("time [us]")
	axis.set_title(f"SLUG ({model_label(result['burn_on'])}): t-x diagram, {result['flyer_speed']:.2f} km/s flyer")
	fig.savefig(output_dir / f"txd_{result['flyer_speed']:.2f}kms.png", dpi=150)
	plt.close(fig)
# Plots and results writing heavily aided by GitHUB coplot -^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^-----------------------------------------------------





#  THIS IS WHERE IT ALL BEGINSTHIS IS WHERE IT ALL BEGINSTHIS IS WHERE IT ALL BEGINSTHIS IS WHERE IT ALL BEGINSTHIS IS WHERE IT ALL BEGINSTHIS IS WHERE IT ALL BEGINS

input_deck_path = Path(__file__).with_name("input_deck.slug") # USER USER USER USER THIS IS WHERE YOU PUT YOUR INPUT DECK !!!!!!!!
deck = {}
with open(input_deck_path, encoding="utf-8") as input_file: # help from copilot on this guy - weird reading a madeup .slug file
	for _, lin in enumerate(input_file, start=1):
		lin = lin.strip()
		if lin.startswith("#") or not lin: # hashag is a comment sign
			continue
		name, _, value = lin.partition("=")
		name = name.strip()
		deck[name] = ast.literal_eval(value.strip())


output_dir = Path(__file__).with_name(deck["output_directory"])
output_dir.mkdir(exist_ok=True)

all_results = {}
for model in deck["models_to_run"]:
	if "hvrb" in model:
		burn_on = True
	else:
		burn_on = False
	
	sub_out_dir = output_dir/  model
	sub_out_dir.mkdir(exist_ok=True)

	results = []
	for flyer_speed in deck["flyer_speeds_km_s"]:

		result = run_it_up(deck, flyer_speed, burn_on)
		
		write_results(result, sub_out_dir)
		plot_snapshots(result, sub_out_dir)
		plot_txd(result, sub_out_dir)
		results.append(result)
  
	plot_pdv(results, deck, sub_out_dir)
	plot_detonation_characteristics(results, deck, sub_out_dir)
	all_results[model] = results

print(f"\nouts in >>{output_dir}<<")