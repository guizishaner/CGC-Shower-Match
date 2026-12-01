// Geometry callbacks for the shared SimpleSpaceShower and SimpleTimeShower.
#pragma once
#include "Pythia8/Event.h"
#include "Pythia8/PartonSystems.h"
#include <utility>

bool cgcHardRecoilInstalled();
std::pair<double, double> cgcHardRecoilPair(const Pythia8::Event&, int);
int cgcTimeRecoilPartner(const Pythia8::Event&, const Pythia8::PartonSystems&,
                        int radiator, int nativeRecoiler, int tag, int sign);
