/*---------------------------------------------------------------------------*\
Copyright (C) 2022 Matthias Renaud, Cyrille Bonamy, Julien Chauchat
                   and contributors

License
    This file is part of sedExnerFoam.

    sedExnerFoam is free software: you can redistribute it and/or modify it
    under the terms of the GNU General Public License as published by
    the Free Software Foundation, either version 3 of the License, or
    (at your option) any later version.

    sedExnerFoam is distributed in the hope that it will be useful, but WITHOUT
    ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or
    FITNESS FOR A PARTICULAR PURPOSE.  See the GNU General Public License
    for more details.

    You should have received a copy of the GNU General Public License
    along with sedExnerFoam.  If not, see <http://www.gnu.org/licenses/>.

Description
    Brownlie (1981) fit of the Shields curve, written with Dstar
    (Rp = Dstar^1.5):
        critShields0 = 0.22 Dstar^-0.9 + 0.06 10^(-7.7 Dstar^-0.9)

\*---------------------------------------------------------------------------*/
#ifndef Brownlie_H
#define Brownlie_H

#include "criticalShieldsModel.H"

namespace Foam
{
namespace criticalShieldsModels
{

class Brownlie
:
    public criticalShieldsModel
{
private:

    //- calculate critical Shields number, computed from dimless diameter
    void calcCriticalShields0
    (
        const dimensionedScalar& Dstar
    ) const;

public:

    // Runtime type information
    TypeName("Brownlie");


    // Constructors

    // Construct from components
    Brownlie(const dictionary& dict);


    // Destructor
    virtual ~Brownlie();
};

} // End namespace bedloadModels
} // End namespace Foam

#endif
