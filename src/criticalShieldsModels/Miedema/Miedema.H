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
    Fit of the Shields curve attributed to Miedema:
        critShields0 = 0.2285 Dstar^-1.02
                       + 0.0575 (1 - exp(-0.0225 Dstar))

\*---------------------------------------------------------------------------*/
#ifndef Miedema_H
#define Miedema_H

#include "criticalShieldsModel.H"

namespace Foam
{
namespace criticalShieldsModels
{

class Miedema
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
    TypeName("Miedema");


    // Constructors

    // Construct from components
    Miedema(const dictionary& dict);

    // Destructor
    virtual ~Miedema();

    dimensionedScalar criticalShields0
    (
        const dimensionedScalar& Dstar
    ) const;
};

} // End namespace bedloadModels
} // End namespace Foam

#endif
